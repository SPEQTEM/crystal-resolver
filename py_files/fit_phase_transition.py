"""Fit the phase-transition intensity model to the vanishing peaks vs T.

Model (fitted independently per peak and per branch, on the integrated
intensities from step 3, each branch trace scaled to its max by default so the
model's O(1) cold intensity holds — use --no-normalize for raw values):

    I(T) = exp(-a * T) * 0.5 * (1 - erf((T - Tc) / (sqrt(2) * sigma))) + baseline

`Tc` is the transition temperature (the erf midpoint), `sigma` the transition
width, `a` an exponential decay of the cold-state intensity with temperature,
and `baseline` a constant offset. Fitted with `scipy.optimize.curve_fit`.

Input is the step-3 long table `integrated_line_profiles/integrated_intensity_long.csv`
(columns: frame_index, temperature_c, branch, region, peak, seed_d, center_used,
window_halfwidth, integrated_intensity, baseline, roi_max). By default the
vanishing peaks of step 4 are fitted (p2.49_shoulder from region1, p3.22 and
p3.63 from region2); `--peaks` overrides the list.

Outputs in `--output-dir` (default: `<series>/phase_transition_analysis`):
`transition_fits.csv` with ALL coefficients per peak x branch (this is where the
fit results live as data, not only in the graph), and one
`phase_transition_{heating,cooling}_with_baseline.png` per branch showing every
peak's data + fitted curve with the coefficients annotated.

Example:
    PYTHONPATH=src:py_files:scripts $VENV py_files/fit_phase_transition.py \
        --csv results/series1_thick_20260623/integrated_line_profiles/integrated_intensity_long.csv \
        --output-dir results/series1_thick_20260623/phase_transition_analysis
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.special import erf

SQRT2 = float(np.sqrt(2.0))

# Vanishing peaks of step 4 (plot_vanishing_peaks.py): region1 + region2 heatmaps.
DEFAULT_PEAKS = ("p2.49_shoulder", "p3.22", "p3.63")


def transition_model(temperature: np.ndarray, a: float, tc: float, sigma: float, baseline: float) -> np.ndarray:
    """I(T) = exp(-a*T) * 0.5 * (1 - erf((T - Tc) / (sqrt(2) * sigma))) + baseline."""
    temperature = np.asarray(temperature, dtype=float)
    return np.exp(-a * temperature) * 0.5 * (1.0 - erf((temperature - tc) / (SQRT2 * sigma))) + baseline


def fit_branch(
    temperature: np.ndarray,
    intensity: np.ndarray,
    *,
    normalize: bool = True,
) -> dict:
    """Fit :func:`transition_model` to one branch of one peak; returns all coefficients + rms.

    The model assumes O(1) cold intensity (exp(-a*T) -> 1 at T=0), so by default the
    trace is scaled to its max first (`normalize=True`); the scale is recorded and the
    baseline/rms are reported in raw units. Multi-start over initial Tc avoids the
    degenerate corner (huge `a`, tiny `sigma`) that raw-scale data otherwise produces.
    """
    temperature = np.asarray(temperature, dtype=float)
    intensity = np.asarray(intensity, dtype=float)
    if temperature.ndim != 1 or intensity.shape != temperature.shape or len(temperature) < 5:
        raise ValueError("need at least 5 paired (temperature, intensity) points")
    order = np.argsort(temperature)
    temperature, intensity = temperature[order], intensity[order]
    scale = float(np.nanmax(np.abs(intensity))) if normalize else 1.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    y = intensity / scale
    t_lo, t_hi = float(temperature.min()), float(temperature.max())
    span = t_hi - t_lo
    # initial Tc candidates: steepest drop of the smoothed trace + quantiles of the range
    smooth = np.convolve(y, np.ones(3) / 3, mode="same")
    tc_gradient = float(temperature[int(np.argmin(np.gradient(smooth, temperature)))])
    tc_candidates = [tc_gradient] + [t_lo + f * span for f in (0.5, 0.6, 0.7, 0.8)]
    lower = [0.0, t_lo, 0.5, -np.inf]
    upper = [0.02, t_hi, span, np.inf]
    best = None
    for tc0 in tc_candidates:
        p0 = [1e-3, tc0, max(5.0, span / 20), float(np.nanmin(y))]
        try:
            popt, _ = curve_fit(transition_model, temperature, y, p0=p0,
                                bounds=(lower, upper), maxfev=20000)
        except (RuntimeError, ValueError):
            continue
        resid = y - transition_model(temperature, *popt)
        rms = float(np.sqrt(np.nanmean(resid**2)))
        if best is None or rms < best[0]:
            best = (rms, popt)
    if best is None:
        raise RuntimeError("curve_fit failed from all initial Tc guesses")
    rms, popt = best
    a, tc, sigma, baseline = (float(v) for v in popt)
    return {
        "a_per_C": a,
        "Tc_C": tc,
        "sigma_C": sigma,
        "baseline": baseline * scale,
        "rms": rms * scale,
        "normalized": bool(normalize),
        "scale": scale,
        "n_points": len(temperature),
        "accepted": bool(np.isfinite(rms) and t_lo < tc < t_hi and sigma > 0),
    }


def run(
    csv_path: Path,
    output_dir: Path,
    *,
    peaks: tuple[str, ...] = DEFAULT_PEAKS,
    normalize: bool = True,
) -> pd.DataFrame:
    """Fit every peak x branch on the integrated intensities; write CSV + PNGs."""
    df = pd.read_csv(csv_path)
    if "peak" not in df.columns or "integrated_intensity" not in df.columns:
        raise ValueError(f"{csv_path} must be the LONG integrated CSV (needs 'peak' and 'integrated_intensity' columns)")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    curves = {}
    for peak in peaks:
        sub_all = df[df["peak"] == peak].dropna(subset=["temperature_c", "integrated_intensity"])
        if sub_all.empty:
            raise ValueError(f"peak {peak!r} not found in {csv_path}")
        for branch, group in sub_all.groupby("branch"):
            group = group.sort_values("temperature_c")
            fit = fit_branch(group["temperature_c"].to_numpy(), group["integrated_intensity"].to_numpy(), normalize=normalize)
            fit.update(branch=branch, peak=peak, region=str(group["region"].iloc[0]))
            rows.append(fit)
            grid = np.linspace(group["temperature_c"].min(), group["temperature_c"].max(), 400)
            # plot fraction of branch max: a/Tc/sigma are scale-invariant, baseline/scale is normalized
            curve = transition_model(grid, fit["a_per_C"], fit["Tc_C"], fit["sigma_C"],
                                     fit["baseline"] / fit["scale"])
            curves.setdefault(branch, []).append(
                (peak, group["temperature_c"].to_numpy(), group["integrated_intensity"].to_numpy() / fit["scale"],
                 grid, curve, fit)
            )
    for branch, items in curves.items():
        fig, ax = plt.subplots(figsize=(9, 5.5))
        text = []
        for peak, t, v, grid, curve, fit in items:
            ax.plot(t, v, "o", ms=3, alpha=0.7, label=f"{peak} data")
            ax.plot(grid, curve, "-", lw=1.5, label=f"{peak} fit")
            ax.axvline(fit["Tc_C"], ls=":", lw=1)
            text.append(f"{peak}: Tc={fit['Tc_C']:.1f} °C, σ={fit['sigma_C']:.1f} °C, "
                        f"a={fit['a_per_C']:.2e} /°C, baseline={fit['baseline']:.4g}, rms={fit['rms']:.4g}")
        ylabel = "integrated intensity / branch max"  # traces are always plotted scaled to max
        ax.set(xlabel="Temperature (°C)", ylabel=ylabel,
               title=f"Phase transition fit (erf + baseline) — {branch}")
        ax.text(0.03, 0.97, "\n".join(text), transform=ax.transAxes, va="top", fontsize=8,
                bbox={"boxstyle": "round", "fc": "white", "ec": "0.7", "alpha": 0.9})
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(output_dir / f"phase_transition_{branch}_with_baseline.png", dpi=150)
        plt.close(fig)
    columns = ["branch", "peak", "region", "a_per_C", "Tc_C", "sigma_C", "baseline", "rms", "n_points", "accepted", "normalized", "scale"]
    out = pd.DataFrame(rows)[columns]
    out.to_csv(output_dir / "transition_fits.csv", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="integrated_intensity_long.csv (long format)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--peaks", nargs="+", default=list(DEFAULT_PEAKS),
                        help="peak columns to fit (default: the step-4 vanishing peaks)")
    parser.add_argument("--no-normalize", action="store_true",
                        help="fit raw intensities (default: scale each branch trace to its max first)")
    args = parser.parse_args()
    out = run(args.csv, args.output_dir, peaks=tuple(args.peaks), normalize=not args.no_normalize)
    print(out.to_string(index=False))
    print("Saved to", args.output_dir)


if __name__ == "__main__":
    main()
