#!/usr/bin/env python3
"""
Figure 2: Training Dynamics Under Limited Data (Combined)

Two-panel figure:
(a) Pure stability reward produces oscillatory behavior and fails to converge
(b) Adding stability as a regularizer to Brier supervision prevents catastrophic collapse

This is the key figure showing WHY stability matters as a regularizer.
"""

import matplotlib.pyplot as plt
import numpy as np
from style import setup_style, COLORS, save_fig

# Panel (a): Pure stability oscillation over training
STABILITY_ONLY_DATA = {
    "steps": [0, 10, 20, 30, 40],
    "gaps": [44.0, 28.5, 14.3, 25.6, 21.9],
}

# Panel (b): Collapse vs regularized (from label efficiency ablation)
COLLAPSE_DATA = {
    "Run B: Pure Brier\n(2 epochs)": {
        "acc": 31.5,
        "color": COLORS["danger"],
    },
    "Run C: +Stability\n(2 epochs)": {
        "acc": 43.6,
        "color": COLORS["success"],
    },
}


def main():
    setup_style()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # =========================================================================
    # Panel (a): Pure Stability Oscillation
    # =========================================================================
    ax1 = axes[0]

    ax1.plot(
        STABILITY_ONLY_DATA["steps"],
        STABILITY_ONLY_DATA["gaps"],
        color=COLORS["stability"],
        linewidth=2.5,
        marker="o",
        markersize=8,
        markeredgecolor="white",
        markeredgewidth=2,
    )

    # Perfect calibration reference
    ax1.axhline(
        y=0,
        color=COLORS["neutral"],
        linestyle="--",
        linewidth=1.5,
        alpha=0.6,
    )

    # Annotation: no ground-truth anchor
    ax1.annotate(
        "no ground-truth\nanchor",
        xy=(30, 25.6),
        xytext=(35, 38),
        fontsize=10,
        color=COLORS["stability"],
        fontweight="medium",
        ha="center",
        arrowprops=dict(
            arrowstyle="->",
            color=COLORS["stability"],
            lw=1.5,
            connectionstyle="arc3,rad=0.2",
        ),
    )

    # Mark the oscillation
    ax1.annotate(
        "oscillates",
        xy=(20, 14.3),
        xytext=(10, 8),
        fontsize=10,
        color=COLORS["stability"],
        fontweight="medium",
        ha="center",
        arrowprops=dict(
            arrowstyle="->",
            color=COLORS["stability"],
            lw=1.5,
            connectionstyle="arc3,rad=-0.2",
        ),
    )

    ax1.set_xlabel("Training Step", fontweight="medium")
    ax1.set_ylabel("Calibration Gap (%)", fontweight="medium")
    ax1.set_title("(a) Pure Stability Reward", fontsize=13)
    ax1.set_ylim(-5, 50)
    ax1.set_xlim(-2, 45)

    # Add text box explaining the problem
    ax1.text(
        0.97, 0.97,
        "Without labels:\nno convergence",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        color=COLORS["neutral"],
        style="italic",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#e5e7eb", alpha=0.9),
    )

    # =========================================================================
    # Panel (b): Collapse Prevention
    # =========================================================================
    ax2 = axes[1]

    labels = list(COLLAPSE_DATA.keys())
    accs = [COLLAPSE_DATA[l]["acc"] for l in labels]
    colors = [COLLAPSE_DATA[l]["color"] for l in labels]

    x = np.arange(len(labels))
    bar_width = 0.55

    bars = ax2.bar(x, accs, color=colors, edgecolor="white", linewidth=2, width=bar_width)

    # Value labels
    for bar, acc in zip(bars, accs):
        ax2.annotate(
            f"{acc:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, acc),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=13,
            fontweight="bold",
        )

    # Collapse annotation
    ax2.annotate(
        "COLLAPSE",
        xy=(0, 31.5),
        xytext=(0, 18),
        ha="center",
        fontsize=11,
        fontweight="bold",
        color=COLORS["danger"],
    )

    # Recovery annotation with arrow
    ax2.annotate(
        "",
        xy=(1, 43.6),
        xytext=(0, 31.5),
        arrowprops=dict(
            arrowstyle="->",
            color=COLORS["success"],
            lw=2.5,
            connectionstyle="arc3,rad=-0.3",
        ),
    )
    ax2.annotate(
        "+12%\nrecovered",
        xy=(0.5, 38),
        ha="center",
        fontsize=10,
        fontweight="bold",
        color=COLORS["success"],
    )

    # Text box explaining the solution
    ax2.text(
        0.97, 0.97,
        "regularized\ntraining dynamics",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=10,
        color=COLORS["success"],
        fontweight="medium",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#e5e7eb", alpha=0.9),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=10)
    ax2.set_ylim(0, 55)
    ax2.set_ylabel("Eval Accuracy (%)", fontweight="medium")
    ax2.set_title("(b) Mixed Brier + Stability", fontsize=13)

    # Note about data scarcity
    ax2.text(
        0.5, -0.12,
        "Both trained 2 epochs on 1,600 questions",
        transform=ax2.transAxes,
        ha="center",
        fontsize=9,
        color=COLORS["neutral"],
        style="italic",
    )

    plt.tight_layout()
    save_fig(fig, "fig2_combined_training_dynamics")
    plt.show(block=False)


if __name__ == "__main__":
    main()
