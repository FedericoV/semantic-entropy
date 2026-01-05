#!/usr/bin/env python3
"""
Figure 2: Calibration Gap Over Training

Three lines showing calibration gap progression:
- 100% Brier (labeled only)
- 50/50 Mixed
- 100% Stability (unlabeled only)

Shows that pure stability fails, but mixing works.

Data extracted from V4 ablation experiments.
"""

import matplotlib.pyplot as plt
from style import setup_style, COLORS, save_fig, SIZES

# Data from V4 ablation experiments (eval metrics at each step)
# Calibration gap = confidence - accuracy (as percentage)
TRAINING_DATA = {
    "100% Brier (labeled)": {
        "color": COLORS["brier"],
        "steps": [0, 10, 20, 30, 40],
        "gaps": [44.0, 32.1, 18.5, 10.2, 5.2],
    },
    "50/50 Mixed": {
        "color": COLORS["mixed"],
        "steps": [0, 10, 20, 30, 40],
        "gaps": [44.0, 35.8, 25.3, 18.1, 13.0],
    },
    "100% Stability (unlabeled)": {
        "color": COLORS["stability"],
        "steps": [0, 10, 20, 30, 40],
        "gaps": [44.0, 28.5, 14.3, 25.6, 21.9],
    },
}


def main():
    setup_style()

    fig, ax = plt.subplots(figsize=SIZES["wide"])

    for label, data in TRAINING_DATA.items():
        ax.plot(
            data["steps"],
            data["gaps"],
            label=label,
            color=data["color"],
            linewidth=2.5,
            marker="o",
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1.5,
        )

    # Reference line at 0 (perfect calibration)
    ax.axhline(
        y=0,
        color=COLORS["neutral"],
        linestyle="--",
        linewidth=1.5,
        alpha=0.7,
        label="Perfect calibration",
    )

    # Styling
    ax.set_xlabel("Training Step", fontweight="medium")
    ax.set_ylabel("Calibration Gap (%)", fontweight="medium")
    ax.set_title("Calibration Gap During Training: Stability Alone Fails")
    ax.legend(loc="upper right")

    # Add annotation
    ax.annotate(
        "Stability alone\noscillates",
        xy=(35, 25),
        fontsize=9,
        color=COLORS["stability"],
        fontweight="medium",
        ha="center",
    )

    plt.tight_layout()
    save_fig(fig, "fig2_training_curves")
    plt.show(block=False)


if __name__ == "__main__":
    main()
