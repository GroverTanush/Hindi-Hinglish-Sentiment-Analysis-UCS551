"""Visualization helpers generating all mandatory and supplementary UCS551 plots.

Every plot is generated strictly from real experimental outputs and saved at
high resolution (200 DPI) in results/plots/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .utils import CLASS_NAMES

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
PALETTE = ["#D9534F", "#F0AD4E", "#5CB85C"]  # Negative, Neutral, Positive
OPTIMIZER_COLORS = {
    "batch_gd": "#7F8C8D",
    "sgd": "#E67E22",
    "minibatch_gd": "#3498DB",
    "momentum": "#9B59B6",
    "rmsprop": "#1ABC9C",
    "adam": "#E74C3C",
}


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_class_distribution(
    df: pd.DataFrame,
    out_path: Path,
    title: str = "Class Distribution by Dataset",
    group_col: str | None = "source_dataset",
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))
    if group_col and group_col in df.columns and df[group_col].nunique() > 1:
        ct = pd.crosstab(df[group_col], df["sentiment"])
        for c in CLASS_NAMES:
            if c not in ct.columns:
                ct[c] = 0
        ct = ct[CLASS_NAMES]
        ct.plot(kind="bar", ax=ax, color=PALETTE, edgecolor="white", width=0.72)
        ax.set_xlabel("Dataset Source")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=18, ha="right")
        for container in ax.containers:
            ax.bar_label(container, fmt="%d", fontsize=8, padding=2)
    else:
        counts = df["sentiment"].value_counts().reindex(CLASS_NAMES, fill_value=0)
        bars = ax.bar(CLASS_NAMES, counts.values, color=PALETTE, edgecolor="white", width=0.55)
        for bar, val in zip(bars, counts.values):
            pct = 100.0 * val / max(counts.sum(), 1)
            ax.text(bar.get_x() + bar.get_width() / 2, val + max(counts.values) * 0.015, f"{val:,}\n({pct:.1f}%)", ha="center", fontsize=10, fontweight="bold")
        ax.set_xlabel("Sentiment Class")
    ax.set_ylabel("Number of Samples")
    ax.set_title(title, fontweight="bold", pad=12)
    return _save(fig, out_path)


def plot_text_length_distribution(df: pd.DataFrame, out_path: Path, title: str = "Comment Word Length Distribution") -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for cls, color in zip(CLASS_NAMES, PALETTE):
        sub = df.loc[df["sentiment"] == cls, "word_len"].clip(upper=60)
        axes[0].hist(sub, bins=30, alpha=0.5, label=cls, color=color, density=True)
    axes[0].set_title("Normalized Word Length Histogram (capped at 60)", fontweight="bold")
    axes[0].set_xlabel("Word Count")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    order = [c for c in CLASS_NAMES if c in df["sentiment"].unique()]
    sns.boxplot(
        data=df.assign(word_len_clip=df["word_len"].clip(upper=60)),
        x="sentiment",
        y="word_len_clip",
        order=order,
        palette=PALETTE[: len(order)],
        hue="sentiment",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Word Length by Sentiment Class", fontweight="bold")
    axes[1].set_xlabel("Sentiment")
    axes[1].set_ylabel("Word Count (capped at 60)")
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    return _save(fig, out_path)


def plot_script_distribution(df: pd.DataFrame, out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts = df["script"].value_counts()
    colors = sns.color_palette("Set2", n_colors=len(counts))
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white")
    for bar, val in zip(bars, counts.values):
        pct = 100.0 * val / max(counts.sum(), 1)
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(counts.values) * 0.015, f"{val:,}\n({pct:.1f}%)", ha="center", fontsize=9, fontweight="bold")
    ax.set_title("Script Distribution (Devanagari vs Roman vs Mixed)", fontweight="bold")
    ax.set_xlabel("Detected Script")
    ax.set_ylabel("Sample Count")
    return _save(fig, out_path)


def plot_optimizer_comparison_mandatory(
    histories: dict[str, dict[str, list[float]]],
    out_path: Path,
    subset: list[str] | None = None,
    title: str = "Mandatory Plot 1: Optimizer Comparison (Mini-Batch GD vs Momentum vs Adam)",
) -> Path:
    keys = subset if subset is not None else ["minibatch_gd", "momentum", "adam"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for k in keys:
        if k not in histories:
            continue
        h = histories[k]
        epochs = np.arange(1, len(h["train_loss"]) + 1)
        label = {
            "batch_gd": "Batch GD",
            "sgd": "SGD",
            "minibatch_gd": "Mini-Batch GD",
            "momentum": "Momentum",
            "rmsprop": "RMSProp",
            "adam": "Adam",
        }.get(k, k)
        c = OPTIMIZER_COLORS.get(k, None)
        axes[0].plot(epochs, h["train_loss"], label=f"{label} (train)", color=c, linewidth=2.0)
        if h.get("val_loss"):
            axes[1].plot(epochs, h["val_loss"], label=f"{label} (val)", color=c, linewidth=2.0)

    axes[0].set_title("Training Loss vs Epochs", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Categorical Cross-Entropy Loss")
    axes[0].legend()

    axes[1].set_title("Validation Loss vs Epochs", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Loss")
    axes[1].legend()

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    return _save(fig, out_path)


def plot_all_six_optimizers(histories: dict[str, dict[str, list[float]]], out_path: Path) -> Path:
    return plot_optimizer_comparison_mandatory(
        histories,
        out_path,
        subset=["batch_gd", "sgd", "minibatch_gd", "momentum", "rmsprop", "adam"],
        title="All Six Scratch Optimizers: Training & Validation Loss Convergence",
    )


def plot_overfitting_curves(
    history: dict[str, list[float]],
    out_path: Path,
    title: str = "Mandatory Plot 2: Training vs Validation Loss & Accuracy",
) -> Path:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epochs, history["train_loss"], label="Training CE Loss (unweighted, no reg)", color="#2980B9", linewidth=2.2)
    if history.get("val_loss"):
        axes[0].plot(epochs, history["val_loss"], label="Validation CE Loss (unweighted, no reg)", color="#E74C3C", linewidth=2.2, linestyle="--")
    axes[0].set_title("Comparable Loss Curve (Overfitting Analysis)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Unweighted Cross-Entropy Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Training Accuracy", color="#27AE60", linewidth=2.2)
    if history.get("val_acc"):
        axes[1].plot(epochs, history["val_acc"], label="Validation Accuracy", color="#8E44AD", linewidth=2.2, linestyle="--")
    axes[1].set_title("Accuracy Curve", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    return _save(fig, out_path)


def plot_activation_comparison(
    act_histories: dict[str, dict[str, list[float]]],
    act_metrics: dict[str, dict[str, float]],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"sigmoid": "#3498DB", "tanh": "#9B59B6", "relu": "#E74C3C", "leaky_relu": "#2ECC71"}
    labels = {"sigmoid": "Sigmoid", "tanh": "Tanh", "relu": "ReLU", "leaky_relu": "Leaky ReLU"}

    for act, h in act_histories.items():
        epochs = np.arange(1, len(h["val_loss"]) + 1)
        axes[0].plot(epochs, h["val_loss"], label=labels.get(act, act), color=colors.get(act), linewidth=2.0)
    axes[0].set_title("Validation Loss by Activation Function", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss")
    axes[0].legend()

    names = [labels.get(a, a) for a in act_metrics]
    f1s = [act_metrics[a]["macro_f1"] for a in act_metrics]
    accs = [act_metrics[a]["accuracy"] for a in act_metrics]
    x = np.arange(len(names))
    w = 0.35
    b1 = axes[1].bar(x - w / 2, accs, w, label="Accuracy", color="#3498DB")
    b2 = axes[1].bar(x + w / 2, f1s, w, label="Macro F1", color="#E67E22")
    axes[1].bar_label(b1, fmt="%.3f", fontsize=8, padding=2)
    axes[1].bar_label(b2, fmt="%.3f", fontsize=8, padding=2)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[1].set_ylim(0, min(1.0, max(max(accs), max(f1s)) + 0.18))
    axes[1].set_ylabel("Score")
    axes[1].set_title("Validation Performance by Activation", fontweight="bold")
    axes[1].legend(loc="lower right", framealpha=0.95)

    fig.suptitle("Mandatory Plot 3: Activation Function Comparison", fontsize=13, fontweight="bold", y=1.02)
    return _save(fig, out_path)


def plot_ml_vs_dnn(comparison_df: pd.DataFrame, out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(12, 6))
    df_plot = comparison_df.sort_values("macro_f1", ascending=True)
    y = np.arange(len(df_plot))
    h = 0.38
    colors_acc = ["#2980B9" if "DNN" not in str(m) else "#C0392B" for m in df_plot["model"]]
    b1 = ax.barh(y - h / 2, df_plot["accuracy"], h, label="Accuracy", color=colors_acc, alpha=0.9)
    b2 = ax.barh(y + h / 2, df_plot["macro_f1"], h, label="Macro F1", color="#F39C12", alpha=0.9)
    ax.bar_label(b1, fmt="%.3f", fontsize=8, padding=2)
    ax.bar_label(b2, fmt="%.3f", fontsize=8, padding=2)
    ax.set_yticks(y)
    ax.set_yticklabels(df_plot["model"])
    ax.set_xlim(0, min(1.0, float(max(df_plot["accuracy"].max(), df_plot["macro_f1"].max())) + 0.12))
    ax.set_xlabel("Test Set Score")
    ax.set_title("Mandatory Plot 4: Traditional ML vs Scratch DNN Performance (Test Set)", fontweight="bold", pad=12)
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor="#2980B9", alpha=0.9, label="ML Accuracy"),
        Patch(facecolor="#C0392B", alpha=0.9, label="Scratch DNN Accuracy"),
        Patch(facecolor="#F39C12", alpha=0.9, label="Macro F1 (All Models)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", framealpha=0.95)
    return _save(fig, out_path)


def plot_confusion_matrix_grid(cms: dict[str, list[list[int]]], out_path: Path, title: str = "Confusion Matrices (Test Set)") -> Path:
    n = len(cms)
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 4.0 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, (name, cm) in zip(axes_flat, cms.items()):
        cm_arr = np.asarray(cm)
        sns.heatmap(
            cm_arr,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            cbar=False,
            ax=ax,
        )
        ax.set_title(name, fontweight="bold", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    for ax in axes_flat[len(cms):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    return _save(fig, out_path)


def plot_regularization_comparison(reg_df: pd.DataFrame, reg_histories: dict[str, dict[str, list[float]]], out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, h in reg_histories.items():
        ep = np.arange(1, len(h["val_loss"]) + 1)
        axes[0].plot(ep, h["val_loss"], label=name, linewidth=2.0)
    axes[0].set_title("Validation Loss Across Regularization Settings", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss")
    axes[0].legend(fontsize=8)

    x = np.arange(len(reg_df))
    w = 0.35
    b1 = axes[1].bar(x - w / 2, reg_df["val_macro_f1"], w, label="Val Macro F1", color="#27AE60")
    b2 = axes[1].bar(x + w / 2, reg_df["train_val_gap"], w, label="Train–Val Acc Gap", color="#E74C3C")
    axes[1].bar_label(b1, fmt="%.3f", fontsize=8, padding=2)
    axes[1].bar_label(b2, fmt="%.3f", fontsize=8, padding=2)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(reg_df["setting"], rotation=20, ha="right")
    axes[1].set_ylim(0, max(float(reg_df["val_macro_f1"].max()), float(reg_df["train_val_gap"].max())) + 0.16)
    axes[1].set_ylabel("Score / Gap")
    axes[1].set_title("Generalization vs Overfitting Gap", fontweight="bold")
    axes[1].legend(fontsize=8, loc="upper right", framealpha=0.95)

    fig.suptitle("Regularization Ablation Study (Scratch NumPy DNN)", fontsize=13, fontweight="bold", y=1.02)
    return _save(fig, out_path)


def plot_simple_sweep(
    histories: dict[str, dict[str, list[float]]],
    metric_df: pd.DataFrame,
    label_col: str,
    title: str,
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    for k, h in histories.items():
        ep = np.arange(1, len(h["val_loss"]) + 1)
        axes[0].plot(ep, h["val_loss"], label=str(k), linewidth=2.0)
    axes[0].set_title("Validation Loss Curve", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss")
    axes[0].legend()

    x = np.arange(len(metric_df))
    bars = axes[1].bar(x, metric_df["val_macro_f1"], color=sns.color_palette("viridis", len(metric_df)))
    axes[1].bar_label(bars, fmt="%.3f", fontsize=9, padding=2)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metric_df[label_col].astype(str))
    axes[1].set_ylabel("Validation Macro F1")
    axes[1].set_title("Validation Macro F1", fontweight="bold")
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)
    return _save(fig, out_path)


def plot_training_time(comparison_df: pd.DataFrame, out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.2))
    df_p = comparison_df.sort_values("training_time_sec", ascending=True)
    colors = ["#2980B9" if "DNN" not in str(m) else "#E74C3C" for m in df_p["model"]]
    bars = ax.barh(df_p["model"], df_p["training_time_sec"], color=colors)
    ax.bar_label(bars, fmt="%.2fs", fontsize=8, padding=3)
    ax.set_xlabel("Training Time (seconds)")
    ax.set_title("Training Time Comparison: Traditional ML vs Scratch DNN", fontweight="bold")
    return _save(fig, out_path)


def plot_feature_comparison(feat_df: pd.DataFrame, out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(11.5, 5.5))
    df_p = feat_df.sort_values("val_macro_f1", ascending=True)
    bars = ax.barh(df_p["feature_config"], df_p["val_macro_f1"], color=sns.color_palette("mako", len(df_p)))
    ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=3)
    ax.set_xlabel("Validation Macro F1 (Logistic Regression probe)")
    ax.set_title("Feature Representation, Selection & Dimensionality Reduction Comparison", fontweight="bold")
    return _save(fig, out_path)


def plot_optimizer_metrics_summary(opt_df: pd.DataFrame, out_path: Path) -> Path:
    """3-panel summary: Validation Macro F1, Training Time, and Parameter Updates."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    labels = opt_df["model"].str.replace("DNN – ", "", regex=False)
    colors = [OPTIMIZER_COLORS.get(k, "#34495E") for k in opt_df["optimizer"]]

    b1 = axes[0].bar(labels, opt_df["val_macro_f1"], color=colors)
    axes[0].bar_label(b1, fmt="%.3f", fontsize=8, padding=2)
    axes[0].set_ylim(0, min(1.0, float(opt_df["val_macro_f1"].max()) + 0.14))
    axes[0].set_title("Validation Macro F1 (Fixed LR)", fontweight="bold")
    axes[0].set_ylabel("Macro F1")
    axes[0].tick_params(axis="x", rotation=25)

    b2 = axes[1].bar(labels, opt_df["training_time_sec"], color=colors)
    axes[1].bar_label(b2, fmt="%.2fs", fontsize=8, padding=2)
    axes[1].set_title("Training Time (seconds)", fontweight="bold")
    axes[1].set_ylabel("Seconds")
    axes[1].tick_params(axis="x", rotation=25)

    b3 = axes[2].bar(labels, opt_df["num_updates"], color=colors)
    axes[2].bar_label(b3, fmt="%d", fontsize=8, padding=2)
    axes[2].set_yscale("log")
    axes[2].set_title("Parameter Update Count (log scale)", fontweight="bold")
    axes[2].set_ylabel("Updates")
    axes[2].tick_params(axis="x", rotation=25)

    fig.suptitle("Six Scratch Optimizers: Validation F1, Runtime & Unequal Update Budgets", fontsize=13, fontweight="bold", y=1.02)
    return _save(fig, out_path)


def plot_hyperparameter_search(rs_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot validation Macro F1 across Random Search trials and by optimizer."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    df_s = rs_df.sort_values("val_macro_f1", ascending=True)
    axes[0].barh(df_s["trial"].astype(str).radd("T"), df_s["val_macro_f1"], color=sns.color_palette("viridis", len(df_s)))
    axes[0].set_title("Random Search Trials (Val Macro F1)", fontweight="bold")
    axes[0].set_xlabel("Validation Macro F1")
    axes[0].set_ylabel("Trial ID")
    axes[0].tick_params(axis="y", labelsize=8)

    opt_order = rs_df.groupby("optimizer")["val_macro_f1"].median().sort_values(ascending=False).index
    sns.boxplot(data=rs_df, x="optimizer", y="val_macro_f1", order=opt_order, hue="optimizer", legend=False, palette="Set2", ax=axes[1])
    sns.stripplot(data=rs_df, x="optimizer", y="val_macro_f1", order=opt_order, color="#2C3E50", size=5, alpha=0.8, ax=axes[1])
    axes[1].set_title("Trial Validation Macro F1 by Optimizer", fontweight="bold")
    axes[1].set_xlabel("Optimizer")
    axes[1].set_ylabel("Validation Macro F1")

    fig.suptitle("Limited Random Search Hyperparameter Tuning Results (24 Trials)", fontsize=13, fontweight="bold", y=1.02)
    return _save(fig, out_path)
