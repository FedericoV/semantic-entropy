"""
Shared styling for all blog figures.

Usage:
    from style import setup_style, COLORS, save_fig
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path

# Color palette - modern, accessible (Tailwind 500 series for fills)
COLORS = {
    "primary": "#3b82f6",      # Blue-500
    "secondary": "#a855f7",    # Purple-500
    "success": "#22c55e",      # Green-500
    "warning": "#f97316",      # Orange-500
    "danger": "#ef4444",       # Red-500
    "neutral": "#6b7280",      # Gray-500

    # For comparisons
    "baseline": "#94a3b8",     # Slate-400
    "calibrated": "#3b82f6",   # Blue-500
    "brier": "#22c55e",        # Green-500
    "stability": "#f97316",    # Orange-500
    "mixed": "#a855f7",        # Purple-500
}

# Figure sizes (width, height) in inches
SIZES = {
    "single": (6, 4),
    "wide": (8, 4),
    "tall": (6, 6),
    "square": (5, 5),
}


def setup_style():
    """Apply consistent style to all figures."""
    plt.style.use("seaborn-v0_8-whitegrid")

    mpl.rcParams.update({
        # Font (use DejaVu Sans which is bundled with matplotlib)
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 11,

        # Titles (Left-aligned, journalism style)
        "axes.titlelocation": "left",
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlepad": 15,

        # Axes (Clean look)
        "axes.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.linewidth": 1.2,

        # Grid (Subtle dotted)
        "grid.alpha": 0.6,
        "grid.linewidth": 1.0,
        "grid.linestyle": ":",
        "grid.color": "#b0b0b0",

        # Legend
        "legend.fontsize": 10,
        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "#e5e7eb",
        "legend.borderpad": 0.5,

        # Ticks
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "ytick.left": False,

        # Figure
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.2,
    })


def save_fig(fig, name: str, output_dir: str = None):
    """Save figure in multiple formats."""
    if output_dir is None:
        # Default to outputs/ relative to this file
        output_dir = Path(__file__).parent / "outputs"
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save as PNG and SVG
    fig.savefig(output_dir / f"{name}.png", facecolor="white")
    fig.savefig(output_dir / f"{name}.svg", facecolor="white")
    print(f"Saved: {output_dir}/{name}.png")
    print(f"Saved: {output_dir}/{name}.svg")


def add_value_labels(ax, bars, fmt="{:.1f}%", offset=3):
    """Add value labels on top of bars."""
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="medium",
        )
