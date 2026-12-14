"""Plot the thin-vs-thick phase-transition Tc summary figure.

Reads `results/phase_transition_summary_R07559_TCR3310.csv` (columns: set, series,
peak, branch, Tc_C, Tc_err, sigma_C, a_per_C) and writes
`results/phase_transition_thin_vs_thick.png`.

Plotting convention (see ANALYSIS_PIPELINE.md step 5):
- marker: star = heating, triangle = cooling; color per peak
  (p3.22 green, p3.63 purple, p2.49_shoulder orange)
- semi-transparent shaded band (alpha ~0.2, peak color) spanning Tc +/- sigma
  vertically = within-run transition width
- thin BLACK error bar with caps = statistical Tc fit uncertainty
- bulk Tc (~807 C) dashed line in BOTH panels; sigma is NOT in the legend

Usage:
    PYTHONPATH=src:py_files $VENV py_files/plot_phase_transition_summary.py \
        [--summary results/phase_transition_summary_R07559_TCR3310.csv] [--out results/phase_transition_thin_vs_thick.png]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"p3.22": "#2ca02c", "p3.63": "#9467bd", "p2.49_shoulder": "#ff7f0e"}
MARKS = {"heating": "*", "cooling": "^"}
BULK_TC = 807.0
BAND_HALF_WIDTH = 0.14


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path,
                        default=ROOT / "results/phase_transition_summary_R07559_TCR3310.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results/phase_transition_thin_vs_thick.png")
    args = parser.parse_args()

    t = pd.read_csv(args.summary)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0), sharey=True)
    panels = [
        ("thin (labeled T)", t[t.set.str.startswith("thin")]),
        ("thick (R0 = 75.59 ohm, TCR = 3310 ppm)", t[t.set.str.startswith("thick")]),
    ]
    for ax, (label, sub) in zip(axes, panels):
        for i, s in enumerate(["series1", "series2", "series3"]):
            for _, r in sub[sub.series.str.contains(s)].iterrows():
                x = i + (0.09 if r.branch == "heating" else -0.09)
                ax.add_patch(Rectangle((x - BAND_HALF_WIDTH, r.Tc_C - r.sigma_C),
                                       2 * BAND_HALF_WIDTH, 2 * r.sigma_C,
                                       facecolor=COLORS.get(r.peak, "0.5"), alpha=0.2,
                                       edgecolor="none", zorder=1))
                ax.errorbar(x, r.Tc_C, yerr=r.Tc_err, fmt=MARKS[r.branch],
                            color=COLORS.get(r.peak, "0.5"), ecolor="black", elinewidth=1.0,
                            capsize=3, ms=11 if r.branch == "heating" else 7, zorder=3)
        ax.axhline(BULK_TC, color="0.4", ls="--", lw=1)
        ax.text(2.3, BULK_TC + 2, f"bulk ~{BULK_TC:.0f} °C", fontsize=8, color="0.4")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["series1", "series2", "series3"])
        ax.set_title(label, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Tc (°C)")
    lines = []
    for peak in ["p3.22", "p3.63", "p2.49_shoulder"]:
        for branch, m in MARKS.items():
            lines.append((plt.Line2D([], [], marker=m, color=COLORS[peak], ls="",
                                     ms=10 if branch == "heating" else 7), f"{peak} {branch}"))
    lines.append((Rectangle((0, 0), 1, 1, facecolor="0.5", alpha=0.2, edgecolor="none"),
                  "shaded band = ±σ (within-run width)"))
    lines.append((plt.Line2D([], [], color="black", lw=1, marker="|", ms=8),
                  "error bar = Tc fit uncertainty"))
    fig.legend([h for h, _ in lines], [l for _, l in lines], fontsize=8, ncol=4,
               loc="upper center", bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("Phase-transition Tc: thin vs thick (accepted fits)", y=1.14, fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(args.out)


if __name__ == "__main__":
    main()
