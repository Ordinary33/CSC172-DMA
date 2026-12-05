import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from src.config import FIGURES_DIR


def plot_ablation_curve(ablation_df: pd.DataFrame):
    plt.figure(figsize=(9, 5))
    sns.lineplot(
        data=ablation_df,
        x="feature_subset",
        y="cv_macro_f1_mean",
        hue="model",
        marker="o",
        linewidth=2.2,
    )
    plt.title("Feature Ablation Study: 5-Fold CV Macro-F1 Across Feature Subsets", fontsize=12, fontweight="bold")
    plt.xlabel("Feature Subset")
    plt.ylabel("Mean CV Macro-F1")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(title="Classifier")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ablation_curve.png", dpi=300)
    plt.close()


def plot_per_class_f1(detailed_outputs: dict):
    rows = []
    for model_name, info in detailed_outputs.items():
        rep = info["report"]
        for cls in info["labels"]:
            rows.append({
                "Attack Category": cls,
                "Model": model_name,
                "F1-Score": rep.loc[cls, "f1-score"],
            })

    df_plot = pd.DataFrame(rows)
    plt.figure(figsize=(12, 5.5))
    sns.barplot(data=df_plot, x="Attack Category", y="F1-Score", hue="Model")
    plt.title("Holdout Test Per-Class F1-Score Across Attack Categories", fontsize=12, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.ylim(0, 1.05)
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "per_class_f1_comparison.png", dpi=300)
    plt.close()


def plot_confusion_matrices(detailed_outputs: dict):
    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    axes = axes.flatten()

    for idx, (model_name, info) in enumerate(detailed_outputs.items()):
        sns.heatmap(
            info["cm_norm"],
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=info["labels"],
            yticklabels=info["labels"],
            cbar=False,
            ax=axes[idx],
        )
        axes[idx].set_title(f"{model_name} (Row-Normalized)", fontweight="bold")
        axes[idx].set_xlabel("Predicted Category")
        axes[idx].set_ylabel("True Category")
        axes[idx].tick_params(axis="x", rotation=40)

    plt.suptitle("Normalized Confusion Matrices on Holdout Test Set", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrices_grid.png", dpi=300)
    plt.close()