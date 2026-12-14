"""Fit the phase-transition intensity model to the vanishing peaks vs T.

Model (fitted independently per peak and per branch, on the RAW integrated
intensities from step 3 by default — use --normalize to scale each branch trace
to its max instead):

    I(T) = A * exp(-a * T) * 0.5 * (1 - erf((T - Tc) / (sqrt(2) * sigma))) + baseline

`Tc` is the transition temperature (the erf midpoint), `sigma` the transition
width, `a` an exponential decay of the cold-state intensity with temperature,
`A` a free amplitude (carries the overall scale on raw intensities, so `a` does not
have to), and `baseline` a constant offset. Fitted with `scipy.optimize.curve_fit`.
`--a-max` caps `a` so exp(-a*T) stays ~linear over the fit window and the degenerate
large-a/step-like solution is excluded. With `--no-exp` the exponential term is
dropped: I(T) = amplitude * 0.5 * (1 - erf(...)) + baseline.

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
        --output-dir results/series1_thick_20260623/phase_transition_analysis \
        --window p2.49_shoulder:550:850   # optional explicit window per peak (repeatable)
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
# one colour per peak, used for BOTH its data points and its fitted curve
PEAK_COLORS = {"p2.49_shoulder": "tab:orange", "p3.22": "tab:green", "p3.63": "tab:purple"}


def transition_model(temperature: np.ndarray, a: float, tc: float, sigma: float, baseline: float) -> np.ndarray:
    """I(T) = exp(-a*T) * 0.5 * (1 - erf((T - Tc) / (sqrt(2) * sigma))) + baseline."""
    temperature = np.asarray(temperature, dtype=float)
    return np.exp(-a * temperature) * 0.5 * (1.0 - erf((temperature - tc) / (SQRT2 * sigma))) + baseline


def erf_step_model(temperature: np.ndarray, amplitude: float, tc: float, sigma: float, baseline: float) -> np.ndarray:
    """I(T) = amplitude * 0.5 * (1 - erf((T - Tc) / (sqrt(2) * sigma))) + baseline (no exponential term)."""
    temperature = np.asarray(temperature, dtype=float)
    return amplitude * 0.5 * (1.0 - erf((temperature - tc) / (SQRT2 * sigma))) + baseline


def transition_model_sb(temperature: np.ndarray, baseline: float, scale: float, a: float, tc: float, sigma: float) -> np.ndarray:
    """Colleague's variant (TODO ee67e31): I(T) = baseline + (scale - baseline) * exp(-a*T) * 0.5 * (1 - erf(...)).

    `baseline` is the hot-state floor and `scale` the cold-state level, so the
    amplitude and the offset are linked instead of free.
    """
    temperature = np.asarray(temperature, dtype=float)
    return (baseline + (scale - baseline) * np.exp(-a * temperature)
            * 0.5 * (1.0 - erf((temperature - tc) / (SQRT2 * sigma))))


def transition_model_amp_lin(temperature: np.ndarray, amplitude: float, a: float, tc: float, sigma: float,
                             b0: float, b1: float) -> np.ndarray:
    """I(T) = amplitude * exp(-a*T) * 0.5 * (1 - erf(...)) + b0 + b1*T (linear baseline)."""
    temperature = np.asarray(temperature, dtype=float)
    return (amplitude * np.exp(-a * temperature) * 0.5 * (1.0 - erf((temperature - tc) / (SQRT2 * sigma)))
            + b0 + b1 * temperature)


def transition_model_amp(temperature: np.ndarray, amplitude: float, a: float, tc: float, sigma: float, baseline: float) -> np.ndarray:
    """I(T) = amplitude * exp(-a*T) * 0.5 * (1 - erf(...)) + baseline.

    Same shape as :func:`transition_model` but with a free amplitude, so that on RAW
    intensities `a` does not have to absorb the overall scale (which is what makes the
    large-a degenerate solution possible when `a` is uncapped). With a capped `a`, the
    exponential stays ~linear over the fit window and amplitude carries the scale.
    """
    temperature = np.asarray(temperature, dtype=float)
    return amplitude * np.exp(-a * temperature) * 0.5 * (1.0 - erf((temperature - tc) / (SQRT2 * sigma))) + baseline


def locate_transition(temperature: np.ndarray, intensity: np.ndarray) -> float:
    """Temperature of the steepest drop of the 5-point-smoothed trace (transition location)."""
    smooth = np.convolve(intensity, np.ones(5) / 5, mode="same")
    gradient = np.gradient(smooth, temperature)
    return float(temperature[int(np.argmin(gradient))])


def fit_branch(
    temperature: np.ndarray,
    intensity: np.ndarray,
    *,
    normalize: bool = False,
    window_halfwidth: float = 60.0,
    window_low: float | None = None,
    window_high: float | None = None,
    use_exp: bool = True,
    a_max: float = 0.02,
    linear_baseline: bool = False,
    model: str = "amp",
    single_start: bool = False,
    tc_low: float | None = None,
    tc_high: float | None = None,
    baseline_min: float | None = None,
) -> dict:
    """Fit :func:`transition_model` to one branch of one peak; returns all coefficients + rms.

    The fit is restricted to a window: either explicit ``window_low``/``window_high``
    (human/agent-specified, e.g. a known flat/slightly-sloped range), or +-
    ``window_halfwidth`` around the automatically located steepest drop of the
    smoothed trace. Windowing matters because over the full range the model's
    exp(-a*T) cannot reproduce both a flat cold region and a gradual mid-temperature
    decline, so the erf step absorbs the decline (broad sigma, biased Tc); in a local
    window exp(-a*T) is ~linear and the erf step is well identified. By default the
    RAW integrated intensity is fitted (`normalize=False`); with `normalize=True` the
    trace is scaled to its max (the model then has O(1) cold intensity) and the scale
    is recorded with baseline/rms reported in raw units. Multi-start over a/Tc/sigma.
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
    located = locate_transition(temperature, y)
    if window_low is not None and window_high is not None:
        w_lo, w_hi = float(window_low), float(window_high)
    else:
        w_lo, w_hi = max(t_lo, located - window_halfwidth), min(t_hi, located + window_halfwidth)
    in_window = (temperature >= w_lo) & (temperature <= w_hi)
    tt, yy = temperature[in_window], y[in_window]
    if len(tt) < 5:
        tt, yy = temperature, y  # window degenerate (edge location); fall back to full range
        w_lo, w_hi = t_lo, t_hi
    edge = bool(located <= t_lo + 2 * (temperature[1] - temperature[0]) or
                located >= t_hi - 2 * (temperature[-1] - temperature[-2]))
    explicit_window = window_low is not None and window_high is not None
    span = w_hi - w_lo
    # Tc search/bounds range: defaults to the data window, can be narrowed via tc_low/tc_high
    tc_lo, tc_hi = (tc_low if tc_low is not None else w_lo), (tc_high if tc_high is not None else w_hi)
    tc_span = tc_hi - tc_lo
    y_mid = float(np.nanmedian(yy))
    t_mid = 0.5 * (w_lo + w_hi)
    slope0 = float((yy[-1] - yy[0]) / (tt[-1] - tt[0])) if len(tt) > 1 else 0.0
    sb = model == "sb"
    a_cap = min(a_max, 0.02)
    a_scale = float(np.log(1.0 / max(y_mid, 1e-12)) / t_mid) if t_mid > 0 else 0.0
    bmin = -np.inf if baseline_min is None else float(baseline_min)
    if sb:
        # colleague's model (TODO ee67e31): baseline + (scale - baseline) * exp(-a*T) * erf-part
        model_fn = transition_model_sb
        lower = [bmin, 0.0, 0.0, tc_lo, 0.5]
        upper = [np.inf, np.inf, a_cap, tc_hi, max(span, 1.0)]
        a_candidates = sorted({0.0, 1e-3, 3e-3, a_scale, 2 * a_scale})
        a_candidates = [c for c in a_candidates if c <= a_cap] or [0.0]
    elif use_exp:
        # free amplitude so `a` need not absorb the raw scale; cap a so exp(-a*T)
        # stays ~linear over the window (a*span << 1) — a large a makes the
        # exponential absorb the decline and the erf collapse to a step
        model_fn = transition_model_amp_lin if linear_baseline else transition_model_amp
        lower = [0.0, 0.0, tc_lo, 0.5] + ([bmin, -np.inf] if linear_baseline else [bmin])
        upper = [np.inf, a_cap, tc_hi, max(span, 1.0)] + [np.inf] * (2 if linear_baseline else 1)
        a_candidates = sorted({0.0, 1e-3, 3e-3, a_scale, 2 * a_scale})
        a_candidates = [c for c in a_candidates if c <= a_cap] or [0.0]
    else:
        model_fn = erf_step_model  # constant-baseline no-exp variant only
        lower = [0.0, tc_lo, 0.5, bmin]
        upper = [np.inf, tc_hi, max(span, 1.0), np.inf]
        a_candidates = [None]  # amplitude-only parameterisation
    best = None
    if single_start:
        a_candidates = [0.0]
        f_grid = [0.5]
        s_grid = (20.0,)
    else:
        f_grid = np.linspace(0.3, 0.95, 8)
        s_grid = (8.0, 20.0, 50.0)
    for a0 in a_candidates:
        if sb:
            bases = [[max(float(np.nanmin(yy)), bmin), float(np.nanmax(yy)), a0]]
        elif use_exp:
            amp0 = y_mid / max(np.exp(-a0 * t_mid), 1e-12)
            bases = [[f_, a0] for f_ in (amp0, 2.0 * amp0, float(np.nanmax(yy)))]
        else:
            bases = [[f_] for f_ in (max(2.0 * y_mid, 1e-12), 2.0 * max(2.0 * y_mid, 1e-12), float(np.nanmax(yy)))]
        for base in bases:
            for f in f_grid:
                for s0 in s_grid:
                    p0 = base + [tc_lo + f * tc_span, s0]
                    if sb:
                        pass  # baseline/scale already in base
                    elif use_exp and linear_baseline:
                        p0 = p0 + [max(float(np.nanmin(yy)), bmin), slope0]
                    else:
                        p0 = p0 + [max(float(np.nanmin(yy)), bmin)]
                    try:
                        popt, pcov = curve_fit(model_fn, tt, yy, p0=p0,
                                               bounds=(lower, upper), maxfev=40000)
                    except (RuntimeError, ValueError):
                        continue
                    resid = yy - model_fn(tt, *popt)
                    rms = float(np.sqrt(np.nanmean(resid**2)))
                    if best is None or rms < best[0]:
                        best = (rms, popt, pcov)
    if best is None:
        raise RuntimeError("curve_fit failed from all initial guesses")
    rms, popt, pcov = best
    with np.errstate(all="ignore"):
        perr = np.sqrt(np.diag(pcov)) if pcov is not None else np.full(len(popt), np.nan)
    if sb:
        baseline, amplitude, a, tc, sigma = (float(v) for v in popt)
        slope = 0.0
        tc_err, sigma_err = float(perr[3]), float(perr[4])
    elif use_exp:
        if linear_baseline:
            amplitude, a, tc, sigma, baseline, slope = (float(v) for v in popt)
            tc_err, sigma_err = float(perr[2]), float(perr[3])
        else:
            amplitude, a, tc, sigma, baseline = (float(v) for v in popt)
            slope = 0.0
            tc_err, sigma_err = float(perr[2]), float(perr[3])
    else:
        amplitude, tc, sigma, baseline = (float(v) for v in popt)
        a = 0.0
        slope = 0.0
        tc_err, sigma_err = float(perr[1]), float(perr[2])
    baseline_ok = baseline >= -0.1 * float(np.nanmax(np.abs(intensity)))
    # Tc sitting on the edge of the DATA range means the transition is not contained
    # in the measured range -> the fit should be flagged, not accepted silently
    dt = float(temperature[1] - temperature[0]) if len(temperature) > 1 else 1.0
    tc_at_data_edge = bool(tc <= w_lo + 1e-9 or tc >= w_hi - 1e-9 or
                           abs(tc - w_lo) < dt or abs(tc - w_hi) < dt)
    return {
        "a_per_C": a,
        "a_max": float(a_max),
        "amplitude": amplitude * scale,
        "use_exp": bool(use_exp),
        "model": model,
        "Tc_C": tc,
        "Tc_err": tc_err,
        "sigma_C": sigma,
        "sigma_err": sigma_err,
        "baseline": baseline * scale,
        "baseline_slope_per_C": slope * scale,
        "rms": rms * scale,
        "normalized": bool(normalize),
        "scale": scale,
        "n_points": len(tt),
        "located_C": located,
        "window_low_C": w_lo,
        "window_high_C": w_hi,
        "tc_range_low_C": tc_lo,
        "tc_range_high_C": tc_hi,
        "edge_located": edge,
        "explicit_window": explicit_window,
        "tc_at_data_edge": tc_at_data_edge,
        "accepted": bool(np.isfinite(rms) and w_lo < tc < w_hi and sigma > 0
                         and baseline_ok and not tc_at_data_edge
                         and (not edge or explicit_window)),
    }


def parse_window_spec(spec: str) -> tuple[str, float, float]:
    """Parse a `--window PEAK:LOW:HIGH` argument."""
    try:
        peak, low, high = spec.split(":")
        low, high = float(low), float(high)
    except ValueError:
        raise ValueError(f"--window expects PEAK:LOW:HIGH, got {spec!r}") from None
    if not low < high:
        raise ValueError(f"--window expects LOW < HIGH, got {spec!r}")
    return peak, low, high


def run(
    csv_path: Path,
    output_dir: Path,
    *,
    peaks: tuple[str, ...] = DEFAULT_PEAKS,
    normalize: bool = False,
    window_halfwidth: float = 60.0,
    windows: dict[str, tuple[float, float]] | None = None,
    no_window: bool = False,
    use_exp: bool = True,
    a_max: float = 0.02,
    linear_baseline: bool = False,
    model: str = "amp",
    single_start: bool = False,
    tc_range: tuple[float, float] | None = None,
    baseline_min: float | None = None,
    branches: tuple[str, ...] = ("heating", "cooling"),
    tag: str = "",
) -> pd.DataFrame:
    """Fit every peak x branch on the raw integrated intensities; write CSV + PNGs.

    `windows` maps peak -> (low, high) explicit fit windows in °C; peaks without an
    entry use the automatic window (+-`window_halfwidth` around the located drop).
    `no_window=True` fits the full temperature range. `tag` suffixes the output files
    (e.g. tag="nowindow_raw" -> phase_transition_heating_with_baseline_nowindow_raw.png).
    """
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
            if branch not in branches:
                continue
            group = group.sort_values("temperature_c")
            w = (windows or {}).get(peak)
            fit = fit_branch(group["temperature_c"].to_numpy(), group["integrated_intensity"].to_numpy(),
                             normalize=normalize,
                             window_halfwidth=1e12 if no_window else window_halfwidth,
                             window_low=w[0] if w else None, window_high=w[1] if w else None,
                             use_exp=use_exp, a_max=a_max, linear_baseline=linear_baseline, model=model,
                             single_start=single_start,
                             tc_low=tc_range[0] if tc_range else None,
                             tc_high=tc_range[1] if tc_range else None,
                             baseline_min=baseline_min)
            fit.update(branch=branch, peak=peak, region=str(group["region"].iloc[0]))
            rows.append(fit)
            # draw the fitted curve over the FULL branch range (the fit itself used the window)
            grid = np.linspace(float(np.nanmin(group["temperature_c"])), float(np.nanmax(group["temperature_c"])), 200)
            # plot fraction of branch max: a/Tc/sigma are scale-invariant, baseline/scale is normalized
            if fit["model"] == "sb":
                curve = transition_model_sb(grid, fit["baseline"] / fit["scale"], fit["amplitude"] / fit["scale"],
                                            fit["a_per_C"], fit["Tc_C"], fit["sigma_C"])
            elif fit["use_exp"]:
                if fit["baseline_slope_per_C"] != 0.0:
                    curve = transition_model_amp_lin(grid, fit["amplitude"] / fit["scale"], fit["a_per_C"],
                                                     fit["Tc_C"], fit["sigma_C"], fit["baseline"] / fit["scale"],
                                                     fit["baseline_slope_per_C"] / fit["scale"])
                else:
                    curve = transition_model_amp(grid, fit["amplitude"] / fit["scale"], fit["a_per_C"],
                                                 fit["Tc_C"], fit["sigma_C"], fit["baseline"] / fit["scale"])
            else:
                curve = erf_step_model(grid, fit["amplitude"] / fit["scale"], fit["Tc_C"], fit["sigma_C"],
                                       fit["baseline"] / fit["scale"])
            curves.setdefault(branch, []).append(
                (peak, group["temperature_c"].to_numpy(), group["integrated_intensity"].to_numpy() / fit["scale"],
                 grid, curve, fit)
            )
    for branch, items in curves.items():
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for peak, t, v, grid, curve, fit in items:
            color = PEAK_COLORS.get(peak)
            region = fit["region"]
            edge_note = "  [Tc AT DATA EDGE — extend temperature range]" if fit["tc_at_data_edge"] else ""
            ax.plot(t, v, "o", ms=3, alpha=0.75, color=color, label=f"{peak} ({region})")
            ax.plot(grid, curve, "-", lw=1.8, color=color,
                    label=f"{peak} ({region}): Tc={fit['Tc_C']:.1f}±{fit['Tc_err']:.1f} °C, "
                          f"σ={fit['sigma_C']:.1f} °C{edge_note}")
            ax.axvline(fit["Tc_C"], ls=":", lw=1)
        ylabel = "integrated intensity / branch max" if normalize else "integrated intensity (raw)"
        ax.set(xlabel="Temperature (°C)", ylabel=ylabel,
               title=f"Phase transition fit ({'erf·exp' if use_exp else 'erf step, no exp'} + baseline) — {branch}")
        ax.legend(fontsize=7, loc="upper right")
        fig.tight_layout()
        suffix = f"_{tag}" if tag else ""
        fig.savefig(output_dir / f"phase_transition_{branch}_with_baseline{suffix}.png", dpi=150)
        plt.close(fig)
    columns = ["branch", "peak", "region", "model", "a_per_C", "a_max", "amplitude", "use_exp", "Tc_C", "Tc_err",
               "sigma_C", "sigma_err",
               "baseline", "baseline_slope_per_C", "rms", "n_points",
               "accepted", "normalized", "scale", "located_C", "window_low_C", "window_high_C",
               "tc_range_low_C", "tc_range_high_C", "tc_at_data_edge", "edge_located", "explicit_window"]
    out = pd.DataFrame(rows)[columns]
    suffix = f"_{tag}" if tag else ""
    out.to_csv(output_dir / f"transition_fits{suffix}.csv", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="integrated_intensity_long.csv (long format)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--peaks", nargs="+", default=list(DEFAULT_PEAKS),
                        help="peak columns to fit (default: the step-4 vanishing peaks)")
    parser.add_argument("--normalize", action="store_true",
                        help="scale each branch trace to its max before fitting (default: raw integrated intensity)")
    parser.add_argument("--window-halfwidth", type=float, default=60.0,
                        help="auto fit window half-width in °C around the located steepest drop (default 60)")
    parser.add_argument("--window", action="append", default=[], metavar="PEAK:LOW:HIGH",
                        help="explicit fit window in °C for one peak (repeatable), "
                             "e.g. --window p2.49_shoulder:550:850; overrides auto location for that peak")
    parser.add_argument("--no-window", action="store_true",
                        help="fit the full temperature range (no local window)")
    parser.add_argument("--no-exp", action="store_true",
                        help="drop the exp(-a*T) term: fit amplitude * 0.5*(1-erf(...)) + baseline instead")
    parser.add_argument("--a-max", type=float, default=0.02,
                        help="upper bound for a in 1/°C (default 0.02); small values keep exp(-a*T) "
                             "~linear over the fit window and prevent the degenerate large-a solution")
    parser.add_argument("--linear-baseline", action="store_true",
                        help="use a linear baseline b0 + b1*T instead of a constant (exp model only)")
    parser.add_argument("--model", choices=["amp", "sb"], default="amp",
                        help="'amp': A*exp(-aT)*erf-part + baseline; 'sb': colleague's baseline + "
                             "(scale-baseline)*exp(-aT)*erf-part (TODO ee67e31)")
    parser.add_argument("--branches", nargs="+", default=["heating", "cooling"],
                        choices=["heating", "cooling"], help="branches to fit (default: both)")
    parser.add_argument("--single-start", action="store_true",
                        help="single curve_fit start at mid-window, a0=0, sigma0=20 (no multi-start grid)")
    parser.add_argument("--tc-range", type=str, default=None, metavar="LOW:HIGH",
                        help="range where Tc is searched/bounded (default: same as the data window); "
                             "e.g. --tc-range 750:820 fits the full window but restricts Tc to 750-820")
    parser.add_argument("--baseline-min", type=float, default=None,
                        help="lower bound for the baseline parameter (default: unbounded); "
                             "e.g. --baseline-min 0 forces a non-negative baseline")
    parser.add_argument("--tag", default="",
                        help="suffix for output files, e.g. --tag nowindow_raw -> "
                             "phase_transition_heating_with_baseline_nowindow_raw.png")
    args = parser.parse_args()
    windows = {peak: (low, high) for peak, low, high in (parse_window_spec(s) for s in args.window)}
    tc_range = None
    if args.tc_range is not None:
        try:
            lo, hi = (float(v) for v in args.tc_range.split(":"))
        except ValueError:
            raise ValueError(f"--tc-range expects LOW:HIGH, got {args.tc_range!r}") from None
        if not lo < hi:
            raise ValueError(f"--tc-range expects LOW < HIGH, got {args.tc_range!r}")
        tc_range = (lo, hi)
    out = run(args.csv, args.output_dir, peaks=tuple(args.peaks), normalize=args.normalize,
              window_halfwidth=args.window_halfwidth, windows=windows,
              no_window=args.no_window, use_exp=not args.no_exp, a_max=args.a_max,
              linear_baseline=args.linear_baseline, model=args.model, single_start=args.single_start,
              tc_range=tc_range, baseline_min=args.baseline_min,
              branches=tuple(args.branches), tag=args.tag)
    print(out.to_string(index=False))
    print("Saved to", args.output_dir)


if __name__ == "__main__":
    main()
