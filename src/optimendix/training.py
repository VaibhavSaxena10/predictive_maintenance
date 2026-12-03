import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import load_model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from optimendix.constants import (
    SEQ_LENGTH, BATCH_SIZE, EPOCHS, RANDOM_STATE, DATASETS, MAX_RUL, WINDOW_STEP,
    SELECTED_SENSOR_COLS, USE_REGIME_SCALING, MODEL_DIR, RESULTS_DIR
)
from optimendix.data import load_cmapss_train_adv
from optimendix.preprocessing import (
    add_regime_id_kmeans, make_sequences_basic, make_sequences_regime
)
from optimendix.models import build_lstm, build_gru, build_transformer
from optimendix.callbacks import LiveAccuracyTrackerCSV
from optimendix.plotting import (
    save_plot, plot_training_curves, plot_training_curves_from_csv,
    plot_model_rul_comparison, plot_summary
)


# =================== MAIN TRAINING LOOP ===================

def run_benchmark():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = []
    all_preds_dict = {}
    lr_scheduler = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)

    for ds in DATASETS:
        print(f"\n[>>] Processing Dataset: {ds}")
        file_path = os.path.join("data", f"train_{ds}.txt")
        if not os.path.exists(file_path):
            print(f"[X] {file_path} not found. Skipping.")
            continue

        df = load_cmapss_train_adv(file_path, max_rul=MAX_RUL)

        sensor_cols = SELECTED_SENSOR_COLS   # 14 selected sensors

        if USE_REGIME_SCALING and ds in ["FD002", "FD004"]:
            df = add_regime_id_kmeans(df, n_clusters=6, random_state=RANDOM_STATE)
            X, y, _ = make_sequences_regime(
                df,
                seq_length=SEQ_LENGTH,
                step=WINDOW_STEP,
                sensor_cols=sensor_cols
            )
        else:
            X, y, _ = make_sequences_basic(
                df,
                seq_length=SEQ_LENGTH,
                step=WINDOW_STEP,
                sensor_cols=sensor_cols
            )

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE
        )

        ds_model_dir = os.path.join(MODEL_DIR, ds)
        ds_result_dir = os.path.join(RESULTS_DIR, ds)
        os.makedirs(ds_model_dir, exist_ok=True)
        os.makedirs(ds_result_dir, exist_ok=True)

        paths = {
            'LSTM': os.path.join(ds_model_dir, 'lstm.keras'),
            'GRU': os.path.join(ds_model_dir, 'gru.keras'),
            'TRF': os.path.join(ds_model_dir, 'transformer.keras')
        }

        models = {}
        for name, path in paths.items():
            if os.path.exists(path):
                print(f"[LOAD] Loading {name} model for {ds}")
                models[name] = load_model(path, compile=False)
                models[name].compile(optimizer='adam', loss='mse', metrics=['mae'])
                csv_file = os.path.join(ds_result_dir, f"{name}_live_metrics_{ds}.csv")
                if os.path.exists(csv_file):
                    plot_training_curves_from_csv(csv_file, name, ds, ds_result_dir)
            else:
                print(f"[BUILD] Building new {name} model for {ds}")
                if name == 'LSTM':
                    models[name] = build_lstm((X.shape[1], X.shape[2]))
                elif name == 'GRU':
                    models[name] = build_gru((X.shape[1], X.shape[2]))
                else:
                    models[name] = build_transformer((X.shape[1], X.shape[2]))

        for name, model in models.items():
            if not os.path.exists(paths[name]):
                print(f"[TRAIN] Training {name} on {ds} ...")
                cb = EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
                csv_tracker_path = os.path.join(ds_result_dir, f"{name}_live_metrics_{ds}.csv")
                history = model.fit(
                    X_train, y_train,
                    validation_data=(X_val, y_val),
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE,
                    callbacks=[cb, LiveAccuracyTrackerCSV(csv_tracker_path), lr_scheduler],
                    verbose=0
                )
                model.save(paths[name])
                print(f"[SAVED] Saved {name} model to {paths[name]}")
                plot_training_curves(history, name, ds, ds_result_dir)

        preds = {}
        for name, model in models.items():
            print(f"[EVAL] Evaluating {name} on {ds} ...")
            y_pred = model.predict(X_val, batch_size=BATCH_SIZE)
            preds[name] = y_pred.flatten()
            mae = mean_absolute_error(y_val, y_pred)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred))
            r2 = r2_score(y_val, y_pred)
            all_results.append([ds, name, mae, rmse, r2])
            print(f"[RESULT] {name} Results -> MAE: {mae:.3f} | RMSE: {rmse:.3f} | R2: {r2:.3f}")
        all_preds_dict[ds] = preds

        plot_path = os.path.join(ds_result_dir, f"rul_comparison_{ds}.png")
        save_plot(y_val, preds, plot_path)
        print(f"[PLOT] Saved RUL comparison plot -> {plot_path}")

    results_df = pd.DataFrame(all_results, columns=['Dataset', 'Model', 'MAE', 'RMSE', 'R2'])
    csv_out = os.path.join(RESULTS_DIR, "all_datasets_comparison.csv")
    results_df.to_csv(csv_out, index=False)
    print(f"\n[DONE] All done! Consolidated results saved -> {csv_out}")

    summary_plot_path = os.path.join(RESULTS_DIR, "summary_mae_rmse_comparison.png")
    plot_summary(results_df, summary_plot_path)

    rul_comp_path = os.path.join(RESULTS_DIR, "model_rul_comparison.png")
    plot_model_rul_comparison(all_preds_dict, rul_comp_path)
