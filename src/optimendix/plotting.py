import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =================== UTILS & MODELS (unchanged plots for curves) ===================

def save_plot(y_true, preds_dict, out_path, max_points=200):
    plt.figure(figsize=(10, 5))
    n = min(len(y_true), max_points)
    plt.plot(y_true[:n], label='Actual RUL', linewidth=2)
    for name, pred in preds_dict.items():
        plt.plot(pred[:n], label=f'{name} Predicted')
    plt.xlabel('Sample')
    plt.ylabel('RUL')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_training_curves(history, model_name, dataset_name, out_dir):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title(f'{model_name} Loss ({dataset_name})')
    plt.xlabel('Epochs')
    plt.ylabel('MSE')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(history.history['mae'], label='Train MAE')
    plt.plot(history.history['val_mae'], label='Val MAE')
    plt.title(f'{model_name} MAE ({dataset_name})')
    plt.xlabel('Epochs')
    plt.ylabel('MAE')
    plt.legend()
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"{model_name}_accuracy_curve_{dataset_name}.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved training curve for {model_name} -> {out_path}")


def plot_training_curves_from_csv(csv_file, model_name, dataset_name, out_dir):
    df = pd.read_csv(csv_file)
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(df['loss'], label='Train Loss')
    plt.plot(df['val_loss'], label='Val Loss')
    plt.title(f'{model_name} Loss ({dataset_name})')
    plt.xlabel('Epochs')
    plt.ylabel('MSE')
    plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(df['mae'], label='Train MAE')
    plt.plot(df['val_mae'], label='Val MAE')
    plt.title(f'{model_name} MAE ({dataset_name})')
    plt.xlabel('Epochs')
    plt.ylabel('MAE')
    plt.legend()
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"{model_name}_accuracy_curve_{dataset_name}.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved training curve from CSV for {model_name} -> {out_path}")


# =================== COLOR-CHANGED PLOTS ===================

def plot_model_rul_comparison(all_preds_dict, out_path):
    """
    Plots average predicted RUL for each model per dataset with color differentiation.
    """
    datasets = sorted(all_preds_dict.keys())
    model_names = ['LSTM', 'GRU', 'TRF']

    # Prepare data
    data_for_plot = {model: [] for model in model_names}

    for ds in datasets:
        for model in model_names:
            if model in all_preds_dict[ds]:
                preds = all_preds_dict[ds][model]
                avg_rul = np.mean(preds)
                data_for_plot[model].append(avg_rul)
            else:
                data_for_plot[model].append(0)  # fallback if model missing

    x = np.arange(len(datasets))
    width = 0.25
    colors = ["#a50b0b", "#ffd900", "#190aea"]  # Red, Yellow, Blue

    plt.figure(figsize=(12, 6))
    for i, model in enumerate(model_names):
        plt.bar(x + i * width,
                data_for_plot[model],
                width,
                label=model,
                color=colors[i])

    plt.xlabel('Dataset', fontsize=12, fontweight='bold')
    plt.ylabel('Average Predicted RUL', fontsize=12, fontweight='bold')
    plt.title('Model RUL Comparison Across Datasets', fontsize=14, fontweight='bold')
    plt.xticks(x + width, datasets, fontsize=11)
    plt.legend(fontsize=11)
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[PLOT] Saved Model RUL Comparison -> {out_path}")


def plot_summary(results_df, out_path):
    """
    Summary bar charts for MAE, RMSE, and R² across datasets and models.
    """
    datasets = results_df['Dataset'].unique()
    models = results_df['Model'].unique()
    width = 0.2
    x = np.arange(len(datasets))

    colors = ["#a50b0b", "#ffd900", "#190aea"]  # Red, Yellow, Blue

    plt.figure(figsize=(18, 5))

    # MAE
    plt.subplot(1, 3, 1)
    for i, model in enumerate(models):
        vals = results_df[results_df['Model'] == model]['MAE']
        plt.bar(x + i * width,
                vals,
                width=width,
                label=model,
                color=colors[i % len(colors)])
    plt.xticks(x + width * (len(models) - 1) / 2, datasets)
    plt.xlabel('Dataset')
    plt.ylabel('MAE')
    plt.title('MAE Comparison')
    plt.legend()

    # RMSE
    plt.subplot(1, 3, 2)
    for i, model in enumerate(models):
        vals = results_df[results_df['Model'] == model]['RMSE']
        plt.bar(x + i * width,
                vals,
                width=width,
                label=model,
                color=colors[i % len(colors)])
    plt.xticks(x + width * (len(models) - 1) / 2, datasets)
    plt.xlabel('Dataset')
    plt.ylabel('RMSE')
    plt.title('RMSE Comparison')

    # R²
    plt.subplot(1, 3, 3)
    for i, model in enumerate(models):
        vals = results_df[results_df['Model'] == model]['R2']
        plt.bar(x + i * width,
                vals,
                width=width,
                label=model,
                color=colors[i % len(colors)])
    plt.xticks(x + width * (len(models) - 1) / 2, datasets)
    plt.xlabel('Dataset')
    plt.ylabel('R²')
    plt.title('R² Comparison')

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved final summary plot -> {out_path}")
