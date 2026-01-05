#!/usr/bin/env python3
"""
Figure 9: Stability as Regularizer - The Collapse Finding

Two-panel figure showing:
- Left: Accuracy comparison (Run B collapses, Run C doesn't)
- Right: Calibration gap comparison

This is THE key figure for the finding: stability prevents collapse
when training on limited data for multiple epochs.

Data from Label Efficiency Ablation:
- Run A: 1600 questions, 1 epoch, pure Brier -> 49.7% acc, +30.0% gap
- Run B: 1600 questions, 2 epochs, pure Brier -> 31.5% acc, +5.7% gap (COLLAPSE)
- Run C: 1600 questions, 2 epochs, 50/50 mix -> 43.6% acc, +11.4% gap (STABLE)
"""

import matplotlib.pyplot as plt
import numpy as np
from style import setup_style, COLORS, save_fig, SIZES

# Data from label efficiency ablation
DATA = {
    "Run A\n(1 epoch,\npure Brier)": {
        "acc": 49.7,
        "gap": 30.0,
        "color": COLORS["baseline"],
    },
    "Run B\n(2 epochs,\npure Brier)": {
        "acc": 31.5,
        "gap": 5.7,
        "color": COLORS["danger"],  # Red to show collapse
    },
    "Run C\n(2 epochs,\n+stability)": {
        "acc": 43.6,
        "gap": 11.4,
        "color": COLORS["success"],  # Green to show success
    },
}


def main():
    setup_style()

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    labels = list(DATA.keys())
    accs = [DATA[l]["acc"] for l in labels]
    gaps = [DATA[l]["gap"] for l in labels]
    colors = [DATA[l]["color"] for l in labels]

    x = np.arange(len(labels))
    bar_width = 0.6

    # Left panel: Accuracy
    ax1 = axes[0]
    bars1 = ax1.bar(x, accs, color=colors, edgecolor="white", linewidth=2, width=bar_width)

    for bar, acc in zip(bars1, accs):
        ax1.annotate(
            f"{acc:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, acc),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0, 60)
    ax1.set_ylabel("Eval Accuracy (%)", fontsize=11)
    ax1.set_title("Accuracy: Stability Prevents Collapse")

    # Add collapse annotation
    ax1.annotate(
        "COLLAPSE\n(-18%)",
        xy=(1, 31.5),
        xytext=(1, 15),
        ha="center",
        fontsize=10,
        fontweight="bold",
        color=COLORS["danger"],
    )

    # Add recovery annotation
    ax1.annotate(
        "+12%",
        xy=(2, 43.6),
        xytext=(1.5, 43.6),
        ha="center",
        fontsize=10,
        fontweight="bold",
        color=COLORS["success"],
        arrowprops=dict(arrowstyle="->", color=COLORS["success"], lw=1.5),
    )

    # Right panel: Calibration Gap
    ax2 = axes[1]
    bars2 = ax2.bar(x, gaps, color=colors, edgecolor="white", linewidth=2, width=bar_width)

    for bar, gap in zip(bars2, gaps):
        ax2.annotate(
            f"+{gap:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, gap),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    # Perfect calibration line
    ax2.axhline(y=0, color=COLORS["neutral"], linestyle="--", linewidth=1.5, alpha=0.5)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylim(-5, 40)
    ax2.set_ylabel("Calibration Gap (%)", fontsize=11)
    ax2.set_title("Calibration: Run B's 'Good' Gap Is Misleading")

    # Add note about Run B
    ax2.annotate(
        "Low gap, but\nmodel collapsed",
        xy=(1, 5.7),
        xytext=(1.6, 20),
        ha="center",
        fontsize=9,
        color=COLORS["danger"],
        arrowprops=dict(arrowstyle="->", color=COLORS["danger"], lw=1.5),
    )

    # Add explanatory text
    ax2.text(
        0.98, 0.95,
        "Lower is better\n(0% = perfect)",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color=COLORS["neutral"],
        style="italic",
    )

    plt.tight_layout()
    save_fig(fig, "fig9_stability_as_regularizer")
    plt.show(block=False)


if __name__ == "__main__":
    main()
