#!/usr/bin/env python3
"""
Figure 3: Ablation Summary

Bar chart showing final calibration gap for each condition.
Clear, decisive comparison.

Data from V4 ablation (corrected metrics, batch 40):
- 100% Brier: 44.9% acc, 50.1% conf, +5.2% gap
- 50/50 Mixed: 42.3% acc, 55.3% conf, +13.0% gap
- 100% Stability: 40.6% acc, 62.5% conf, +21.9% gap
"""

import matplotlib.pyplot as plt
import numpy as np
from style import setup_style, COLORS, save_fig, SIZES

# Final results from V4 ablation (corrected, batch 40)
DATA = {
    "100% Brier\n(labeled)": {"gap": 5.2, "color": COLORS["brier"]},
    "50/50\nMixed": {"gap": 13.0, "color": COLORS["mixed"]},
    "100% Stability\n(unlabeled)": {"gap": 21.9, "color": COLORS["stability"]},
}


def main():
    setup_style()

    fig, ax = plt.subplots(figsize=SIZES["single"])

    conditions = list(DATA.keys())
    gaps = [DATA[c]["gap"] for c in conditions]
    colors = [DATA[c]["color"] for c in conditions]

    x = np.arange(len(conditions))
    bars = ax.bar(
        x,
        gaps,
        color=colors,
        edgecolor="white",
        linewidth=2,
        width=0.6,
    )

    # Add value labels
    for bar, gap in zip(bars, gaps):
        ax.annotate(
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
    ax.axhline(y=0, color=COLORS["neutral"], linestyle="--", linewidth=1.5, alpha=0.5)

    # Highlight the winner
    ax.annotate(
        "Best",
        xy=(0, 5.2),
        xytext=(0, -8),
        ha="center",
        fontsize=11,
        fontweight="bold",
        color=COLORS["brier"],
    )

    # Styling
    ax.set_xticks(x)
    ax.set_xticklabels(conditions)
    ax.yaxis.set_visible(False)
    ax.set_ylim(-5, 30)
    ax.set_title("With Abundant Data: Pure Brier Wins")

    # Add explanatory text
    ax.text(
        0.98, 0.95,
        "Lower is better\n(0% = perfect)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color=COLORS["neutral"],
        style="italic",
    )

    plt.tight_layout()
    save_fig(fig, "fig3_ablation_bars")
    plt.show(block=False)


if __name__ == "__main__":
    main()
