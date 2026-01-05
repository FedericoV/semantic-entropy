#!/usr/bin/env python3
"""
Generate all figures for Part 1 blog post.

Run: python generate_all.py
Output: figures/outputs/*.png and *.svg
"""

import subprocess
import sys
from pathlib import Path


FIGURE_SCRIPTS = [
    "fig1_correlation_comparison.py",
    "fig2_combined_training_dynamics.py",  # Combined: oscillation (a) + collapse prevention (b)
    "fig8_rl_vs_prompting.py",
    # Legacy figures (kept for reference, not in blog):
    # "fig2_training_curves.py",
    # "fig3_ablation_bars.py",
    # "fig9_stability_as_regularizer.py",
]


def main():
    script_dir = Path(__file__).parent

    print("Generating all Part 1 figures...")
    print("=" * 50)

    failed = []

    for script in FIGURE_SCRIPTS:
        script_path = script_dir / script
        print(f"\nRunning {script}...")

        try:
            result = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                cwd=script_dir,
            )
            if result.returncode != 0:
                print(f"  ERROR: {result.stderr}")
                failed.append(script)
            else:
                print(f"  OK")
                if result.stdout:
                    for line in result.stdout.strip().split("\n"):
                        print(f"    {line}")
        except Exception as e:
            print(f"  EXCEPTION: {e}")
            failed.append(script)

    print("\n" + "=" * 50)
    if failed:
        print(f"FAILED: {len(failed)} scripts")
        for f in failed:
            print(f"  - {f}")
        sys.exit(1)
    else:
        print(f"SUCCESS: All {len(FIGURE_SCRIPTS)} figures generated")
        print(f"Output: {script_dir / 'outputs'}")


if __name__ == "__main__":
    main()
