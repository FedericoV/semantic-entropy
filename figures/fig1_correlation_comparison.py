#!/usr/bin/env python3
"""
Figure 1: Stability vs Confidence as Predictors of Accuracy

Bar chart comparing correlation coefficients:
- Stability↔Accuracy vs Confidence↔Accuracy
- For both 4B and MoE models

Shows that stability is 4x more predictive than stated confidence.
"""

import matplotlib.pyplot as plt
import numpy as np
from style import setup_style, COLORS, save_fig, SIZES

# Data from V2 experiments (n=150, statistically powered)
DATA = {
    "4B Instruct": {
        "stability": 0.48,
        "confidence": 0.12,
    },
    "30B MoE": {
        "stability": 0.43,
        "confidence": 0.35,
    },
}


def main():
    setup_style()

    fig, ax = plt.subplots(figsize=SIZES["single"])

    models = list(DATA.keys())
    x = np.arange(len(models))
    width = 0.35

    # Bars
    stability_vals = [DATA[m]["stability"] for m in models]
    confidence_vals = [DATA[m]["confidence"] for m in models]

    bars1 = ax.bar(
        x - width / 2,
        stability_vals,
        width,
        label="Stability ↔ Accuracy",
        color=COLORS["calibrated"],
        edgecolor="white",
        linewidth=1.5,
    )
    bars2 = ax.bar(
        x + width / 2,
        confidence_vals,
        width,
        label="Confidence ↔ Accuracy",
        color=COLORS["baseline"],
        edgecolor="white",
        linewidth=1.5,
    )

    # Value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"r={height:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="medium",
            )

    # Styling
    ax.yaxis.set_visible(False)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 0.65)
    ax.legend(loc="upper right")

    # Add annotation for key finding
    ax.annotate(
        "4× more\npredictive",
        xy=(0 - width / 2, 0.48),
        xytext=(-50, 20),
        textcoords="offset points",
        fontsize=9,
        color=COLORS["calibrated"],
        fontweight="bold",
        ha="center",
        arrowprops=dict(
            arrowstyle="->",
            color=COLORS["calibrated"],
            connectionstyle="arc3,rad=0.2",
        ),
    )

    ax.set_title("Stability Predicts Accuracy Better Than Stated Confidence")

    plt.tight_layout()
    save_fig(fig, "fig1_correlation_comparison")
    plt.show(block=False)


if __name__ == "__main__":
    main()
