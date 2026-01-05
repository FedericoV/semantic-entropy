#!/usr/bin/env python3
"""
Figure 8: RL vs. Prompting

Bar chart comparing Calibration Gap for:
- Zero-shot Baseline
- Aggressive "Super-Prompt"
- Trained model at T=0 (greedy)

Shows that while prompting helps, RL is required for true calibration.

Data from baseline comparisons:
- Untrained: 49.0% acc, 97.5% conf, +48.5% gap
- Super-Prompt: 49.8% acc, 84.9% conf, +35.1% gap
- Trained (T=0): 45.0% acc, 56.7% conf, +11.7% gap
"""

import matplotlib.pyplot as plt
import numpy as np
from style import setup_style, COLORS, save_fig, SIZES

# Data from experiments (TriviaQA / 4B model)
DATA = {
    "Untrained\nBaseline": {"gap": 48.5, "color": COLORS["baseline"]},
    "Super-Prompt\n(Aggressive)": {"gap": 35.1, "color": COLORS["secondary"]},
    "RL Trained\n(T=0)": {"gap": 11.7, "color": COLORS["calibrated"]},
}


def main():
    setup_style()

    fig, ax = plt.subplots(figsize=SIZES["single"])

    labels = list(DATA.keys())
    gaps = [DATA[l]["gap"] for l in labels]
    colors = [DATA[l]["color"] for l in labels]

    x = np.arange(len(labels))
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

    # Styling
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.yaxis.set_visible(False)
    ax.set_ylim(-5, 65)
    ax.set_title("Prompting Is Not Enough: RL Closes the Calibration Gap")

    # Annotate the improvement
    ax.annotate(
        "~3x better\nthan prompting",
        xy=(2, 11.7),
        xytext=(2, 30),
        ha="center",
        fontsize=11,
        fontweight="bold",
        color=COLORS["calibrated"],
        arrowprops=dict(arrowstyle="<-", color=COLORS["calibrated"], lw=2)
    )

    plt.tight_layout()
    save_fig(fig, "fig8_rl_vs_prompting")
    plt.show(block=False)


if __name__ == "__main__":
    main()
