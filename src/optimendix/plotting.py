import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MODEL_COLORS = ["#a50b0b", "#ffd900", "#190aea"]  # Red, Yellow, Blue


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


def plot_training_curves(metrics, model_name, dataset_name, out_dir):
    """Plot loss and MAE curves.

    `metrics` is anything indexable by 'loss', 'val_loss', 'mae', 'val_mae':
    a Keras `History.history` dict or a DataFrame read from the per-epoch CSV.
    """
    plt.figure(figsize=(10, 4))
    for idx, (key, label, ylabel) in enumerate([('loss', 'Loss', 'MSE'), ('mae', 'MAE', 'MAE')], 1):
        plt.subplot(1, 2, idx)
        plt.plot(metrics[key], label=f'Train {label}')
        plt.plot(metrics[f'val_{key}'], label=f'Val {label}')
        plt.title(f'{model_name} {label} ({dataset_name})')
        plt.xlabel('Epochs')
        plt.ylabel(ylabel)
        plt.legend()
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"{model_name}_accuracy_curve_{dataset_name}.png")
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved training curve for {model_name} -> {out_path}")


def plot_training_curves_from_csv(csv_file, model_name, dataset_name, out_dir):
    plot_training_curves(pd.read_csv(csv_file), model_name, dataset_name, out_dir)


def plot_model_rul_comparison(all_preds_dict, out_path):
    """
    Plots average predicted RUL for each model per dataset with color differentiation.
    """
    datasets = sorted(all_preds_dict.keys())
    model_names = ['LSTM', 'GRU', 'TRF']

    data_for_plot = {model: [] for model in model_names}
    for ds in datasets:
        for model in model_names:
            if model in all_preds_dict[ds]:
                data_for_plot[model].append(np.mean(all_preds_dict[ds][model]))
            else:
                data_for_plot[model].append(0)  # fallback if model missing

    x = np.arange(len(datasets))
    width = 0.25

    plt.figure(figsize=(12, 6))
    for i, model in enumerate(model_names):
        plt.bar(x + i * width,
                data_for_plot[model],
                width,
                label=model,
                color=MODEL_COLORS[i])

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

    plt.figure(figsize=(18, 5))
    for idx, (metric, label) in enumerate([('MAE', 'MAE'), ('RMSE', 'RMSE'), ('R2', 'R²')], 1):
        plt.subplot(1, 3, idx)
        for i, model in enumerate(models):
            vals = results_df[results_df['Model'] == model][metric]
            plt.bar(x + i * width,
                    vals,
                    width=width,
                    label=model,
                    color=MODEL_COLORS[i % len(MODEL_COLORS)])
        plt.xticks(x + width * (len(models) - 1) / 2, datasets)
        plt.xlabel('Dataset')
        plt.ylabel(label)
        plt.title(f'{label} Comparison')
        if idx == 1:
            plt.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"[PLOT] Saved final summary plot -> {out_path}")
