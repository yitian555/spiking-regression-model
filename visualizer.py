#!/usr/bin/env python3
# -*- coding: gbk -*-

# ==========================================
# ?? 核心修复：强制使用非交互式后端，彻底杜绝 GTK3 报错！
# ==========================================
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, Optional
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ==========================================
# ?? NeurIPS 学术级图表全局样式设置
# ==========================================
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'  # 让图表中的数学符号看起来像 LaTeX 渲染的
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['figure.dpi'] = 300  # 高清渲染
plt.rcParams['savefig.dpi'] = 300  # 顶会标准 300 DPI

# 学术配色方案
COLOR_TRAIN = '#1f77b4'  # 稳重的学术蓝
COLOR_VAL = '#d62728'  # 醒目的学术红
COLOR_SCATTER_1 = '#2ca02c'  # 乙烯绿
COLOR_SCATTER_2 = '#ff7f0e'  # CO橙


def _add_model_info_box(ax, model_info: str, loc='lower right'):
    """在图表中添加统一格式的模型参数标注框"""
    if not model_info:
        return
    props = dict(boxstyle='square,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray', linewidth=0.8)

    if loc == 'lower right':
        x, y = 0.96, 0.04
        ha, va = 'right', 'bottom'
    elif loc == 'upper left':
        x, y = 0.04, 0.96
        ha, va = 'left', 'top'
    else:
        x, y = 0.96, 0.04
        ha, va = 'right', 'bottom'

    ax.text(x, y, model_info, transform=ax.transAxes, fontsize=9,
            verticalalignment=va, horizontalalignment=ha, bbox=props, family='monospace')


def plot_r2_comparison(history: Dict, save_path: str = None, model_info: str = None):
    plt.figure(figsize=(8, 5))

    epochs_train = range(1, len(history['train_r2']) + 1)
    epochs_val = range(1, len(history['val_r2']) + 1)

    plt.plot(epochs_train, history['train_r2'], color=COLOR_TRAIN, linewidth=2.0, alpha=0.85, label='Training $R^2$')
    plt.plot(epochs_val, history['val_r2'], color=COLOR_VAL, linewidth=2.0, alpha=0.85, label='Validation $R^2$')

    if len(history['val_r2']) > 0:
        best_val_r2 = max(history['val_r2'])
        best_epoch = history['val_r2'].index(best_val_r2) + 1
        plt.scatter(best_epoch, best_val_r2, color=COLOR_VAL, s=80, edgecolors='black', linewidths=1.5, zorder=5)
        plt.annotate(f'Best: {best_val_r2:.4f}', (best_epoch, best_val_r2),
                     textcoords="offset points", xytext=(-10, 10), ha='right', fontsize=11, fontweight='bold')

    plt.title('Convergence of Coefficient of Determination ($R^2$)', fontweight='bold', pad=15)
    plt.xlabel('Training Epochs')
    plt.ylabel('$R^2$ Score')
    plt.legend(loc='lower left', frameon=False)
    plt.grid(True, linestyle='--', alpha=0.4)

    _add_model_info_box(plt.gca(), model_info, loc='lower right')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def plot_mae_comparison(history: Dict, save_path: str = None, model_info: str = None):
    plt.figure(figsize=(8, 5))

    epochs_train = range(1, len(history['train_mae']) + 1)
    epochs_val = range(1, len(history['val_mae']) + 1)

    plt.plot(epochs_train, history['train_mae'], color=COLOR_TRAIN, linewidth=2.0, alpha=0.85, label='Training MAE')
    plt.plot(epochs_val, history['val_mae'], color=COLOR_VAL, linewidth=2.0, alpha=0.85, label='Validation MAE')

    if len(history['val_mae']) > 0:
        best_val_mae = min(history['val_mae'])
        best_epoch = history['val_mae'].index(best_val_mae) + 1
        plt.scatter(best_epoch, best_val_mae, color=COLOR_VAL, s=80, edgecolors='black', linewidths=1.5, zorder=5)
        plt.annotate(f'Best: {best_val_mae:.2f}', (best_epoch, best_val_mae),
                     textcoords="offset points", xytext=(10, 10), ha='left', fontsize=11, fontweight='bold')

    plt.title('Convergence of Mean Absolute Error (MAE)', fontweight='bold', pad=15)
    plt.xlabel('Training Epochs')
    plt.ylabel('MAE (ppm)')
    plt.legend(loc='upper right', frameon=False)
    plt.grid(True, linestyle='--', alpha=0.4)

    _add_model_info_box(plt.gca(), model_info, loc='upper center')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def plot_scatter_actual_vs_predicted(trues: np.ndarray, preds: np.ndarray,
                                     dataset_type: str = "Dataset",
                                     gas_names: list = None,
                                     save_path: str = None,
                                     model_info: str = None):
    if gas_names is None:
        gas_names = ['CO', 'Ethylene']

    n_gases = trues.shape[1]
    fig, axes = plt.subplots(1, n_gases, figsize=(6 * n_gases, 5.5))
    if n_gases == 1:
        axes = [axes]

    for i, (ax, gas_name) in enumerate(zip(axes, gas_names)):
        t, p = trues[:, i], preds[:, i]
        r2, rmse = r2_score(t, p), np.sqrt(mean_squared_error(t, p))
        color = COLOR_SCATTER_1 if i == 0 else COLOR_SCATTER_2

        # 使用较小的点和半透明度来体现数据密度
        ax.scatter(t, p, alpha=0.4, s=15, c=color, edgecolors='none')

        max_val, min_val = max(t.max(), p.max()), min(t.min(), p.min())
        # 完美拟合线
        ax.plot([min_val, max_val], [min_val, max_val], 'k--', lw=1.5, alpha=0.8, label='Ideal ($y=x$)')

        from scipy import stats
        slope, intercept, _, _, _ = stats.linregress(t, p)
        regression_line = slope * np.array([min_val, max_val]) + intercept
        ax.plot([min_val, max_val], regression_line, color=COLOR_VAL, lw=2, alpha=0.8, label='Linear Fit')

        ax.set_title(f'{gas_name} Regression', fontsize=15, fontweight='bold', pad=10)
        ax.set_xlabel('Ground Truth Concentration (ppm)')
        ax.set_ylabel('Predicted Concentration (ppm)')

        # 学术风指标框
        metric_str = f'$R^2$ = {r2:.4f}\nRMSE = {rmse:.2f}\n$y$ = {slope:.2f}$x$ + {intercept:.2f}'
        ax.text(0.05, 0.95, metric_str, transform=ax.transAxes, fontsize=11,
                verticalalignment='top',
                bbox=dict(boxstyle='square,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray'))

        ax.legend(loc='lower right', frameon=False)
        ax.grid(True, linestyle='--', alpha=0.4)

        # 将模型参数印在第一个子图上
        if i == 0:
            _add_model_info_box(ax, model_info, loc='lower right')

    plt.suptitle(f'{dataset_type} Set: Ground Truth vs. Prediction', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def plot_prediction_vs_actual_samples(trues: np.ndarray, preds: np.ndarray,
                                      n_samples: int = 100,
                                      dataset_type: str = "Dataset",
                                      gas_names: list = None,
                                      save_path: str = None,
                                      model_info: str = None):
    if gas_names is None:
        gas_names = ['CO', 'Ethylene']

    n_gases = trues.shape[1]
    n_display = min(n_samples, len(trues))
    fig, axes = plt.subplots(n_gases, 1, figsize=(10, 3.5 * n_gases))
    if n_gases == 1:
        axes = [axes]

    sample_indices = range(n_display)

    for i, (ax, gas_name) in enumerate(zip(axes, gas_names)):
        t, p = trues[sample_indices, i], preds[sample_indices, i]

        ax.plot(sample_indices, t, color='black', linewidth=2.0, label='Ground Truth', alpha=0.8)
        ax.plot(sample_indices, p, color=COLOR_VAL, linestyle='--', linewidth=2.0, label='Prediction', alpha=0.9)

        ax.set_title(f'{gas_name} - Transient Response Tracking', fontsize=13, fontweight='bold', pad=10)
        ax.set_xlabel('Time Steps (Samples)')
        ax.set_ylabel('Concentration (ppm)')

        ax.legend(loc='upper right', frameon=False, ncol=2)
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.set_xlim(0, n_display)

    if model_info:
        fig.text(0.01, 0.01, model_info, fontsize=9, family='monospace',
                 bbox=dict(boxstyle='square,pad=0.3', facecolor='white', alpha=0.8, edgecolor='gray'))

    plt.suptitle(f'{dataset_type} Set: Real-time Concentration Tracking (Subset)', fontsize=15, fontweight='bold',
                 y=1.05)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def plot_training_history(history: Dict, save_path: str = None, model_info: str = None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Loss
    ax1 = axes[0]
    ax1.plot(range(1, len(history['train_loss']) + 1), history['train_loss'], color=COLOR_TRAIN, lw=2, label='Train')
    if history.get('val_loss'):
        ax1.plot(range(1, len(history['val_loss']) + 1), history['val_loss'], color=COLOR_VAL, lw=2, label='Val')
    ax1.set_title('Huber / MSE Loss', fontweight='bold')
    ax1.set_xlabel('Epochs')
    ax1.legend(frameon=False)
    ax1.grid(True, ls='--', alpha=0.4)

    # R2
    ax2 = axes[1]
    if history.get('train_r2'):
        ax2.plot(range(1, len(history['train_r2']) + 1), history['train_r2'], color=COLOR_TRAIN, lw=2)
    if history.get('val_r2'):
        ax2.plot(range(1, len(history['val_r2']) + 1), history['val_r2'], color=COLOR_VAL, lw=2)
    ax2.set_title('R-squared ($R^2$)', fontweight='bold')
    ax2.set_xlabel('Epochs')
    ax2.grid(True, ls='--', alpha=0.4)

    # RMSE / MAE
    ax3 = axes[2]
    if history.get('train_rmse'):
        ax3.plot(range(1, len(history['train_rmse']) + 1), history['train_rmse'], color=COLOR_TRAIN, lw=2)
    if history.get('val_rmse'):
        ax3.plot(range(1, len(history['val_rmse']) + 1), history['val_rmse'], color=COLOR_VAL, lw=2)
    ax3.set_title('Root Mean Square Error (RMSE)', fontweight='bold')
    ax3.set_xlabel('Epochs')
    ax3.grid(True, ls='--', alpha=0.4)

    _add_model_info_box(ax3, model_info, loc='upper right')

    plt.suptitle('Overall SNN Training Dynamics', fontsize=16, fontweight='bold', y=1.05)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def create_required_plots(history: Dict,
                          train_trues: Optional[np.ndarray] = None,
                          train_preds: Optional[np.ndarray] = None,
                          val_trues: Optional[np.ndarray] = None,
                          val_preds: Optional[np.ndarray] = None,
                          test_trues: Optional[np.ndarray] = None,
                          test_preds: Optional[np.ndarray] = None,
                          gas_names: list = None,
                          model_info: str = None):
    print("\n" + "=" * 60)
    print("?? Generating NeurIPS-Quality Visualization Plots (Silently)")
    print("=" * 60)

    plot_training_history(history, save_path='training_history.png', model_info=model_info)
    plot_r2_comparison(history, save_path='r2_comparison.png', model_info=model_info)
    plot_mae_comparison(history, save_path='mae_comparison.png', model_info=model_info)

    if val_trues is not None:
        plot_scatter_actual_vs_predicted(val_trues, val_preds, "Validation", gas_names, 'val_scatter.png', model_info)
    if test_trues is not None:
        plot_scatter_actual_vs_predicted(test_trues, test_preds, "Test", gas_names, 'test_scatter.png', model_info)
        plot_prediction_vs_actual_samples(test_trues, test_preds, 100, "Test", gas_names, 'test_first_100_samples.png',
                                          model_info)

    print("? All high-resolution plots have been saved successfully!")
    print("=" * 60)