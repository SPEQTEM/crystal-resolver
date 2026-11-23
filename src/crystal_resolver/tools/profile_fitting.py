"""Generic line fitting on one-dimensional diffraction profiles.

Single-profile in, structured result out: these helpers are independent of any
experiment workflow and are meant to be composed by callers (or agents) that loop
over files themselves.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.special import voigt_profile


@dataclass(slots=True)
class LocalPeakFit:
    center_q: float
    area: float
    fwhm_q: float
    height: float
    baseline: float
    residual_rms: float
    bound_limited: bool
    success: bool


def fit_local_peak(
    q: np.ndarray,
    observed: np.ndarray,
    target_q: float,
    half_window_q: float,
    *,
    initial_fwhm_q: float = 0.003,
) -> LocalPeakFit:
    """Fit one Gaussian plus a free local linear baseline, retaining negative data.

    Targets must be isolated: unresolved neighbouring lines invalidate a single-line
    width. The nonnegative area is a line measurement, not a detection or phase fraction.
    A bound-limited width/position must be flagged rather than treated as a grain size.
    """
    q, observed = np.asarray(q, float), np.asarray(observed, float)
    if q.ndim != 1 or observed.shape != q.shape or not np.isfinite(q).all():
        raise ValueError("q and observed must be matching finite one-dimensional arrays")
    if np.any(np.diff(q) <= 0) or half_window_q <= 0 or initial_fwhm_q <= 0:
        raise ValueError("q must increase and fit widths must be positive")
    chosen = (np.abs(q - target_q) <= half_window_q) & np.isfinite(observed)
    x, y = q[chosen] - target_q, observed[chosen]
    if len(x) < 9:
        raise ValueError("Peak window needs at least nine valid samples")
    step = float(np.median(np.diff(q)))
    scale = max(float(np.ptp(y)), float(np.std(y)), 1e-12)
    y = y / scale
    baseline = float(np.median(np.r_[y[:3], y[-3:]]))
    width_bounds = (0.5 * step, half_window_q / 2)
    sigma0 = np.clip(initial_fwhm_q / 2.35482, width_bounds[0] * 1.01,
                     width_bounds[1] * 0.99)
    center_limit = half_window_q * 0.4
    bounds = ([0, -center_limit, width_bounds[0], -np.inf, -np.inf],
              [np.inf, center_limit, width_bounds[1], np.inf, np.inf])

    def model(p):
        height, shift, sigma, offset, slope = p
        return height * np.exp(-0.5 * ((x - shift) / sigma) ** 2) + offset + slope * x

    result = least_squares(lambda p: model(p) - y,
                           [max(float(y.max() - baseline), 1e-6), 0, sigma0, baseline, 0],
                           bounds=bounds, x_scale="jac", max_nfev=250)
    height, shift, sigma, offset, _ = result.x
    limited = (abs(shift) >= 0.98 * center_limit or sigma >= .98 * width_bounds[1]
               or sigma <= 1.02 * width_bounds[0])
    return LocalPeakFit(
        float(target_q + shift), float(height * scale * sigma * np.sqrt(2 * np.pi)),
        float(sigma * 2.35482), float(height * scale), float(offset * scale),
        float(np.sqrt(np.mean(result.fun**2)) * scale), bool(limited), bool(result.success),
    )


def _robust_sigma(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    return 1.4826 * mad if mad > 0 else float(np.std(finite))


def voigt_fwhm(sigma: float, gamma: float) -> float:
    """Olivero–Longbothum approximation of the Voigt profile FWHM."""
    f_g = 2.0 * sigma * np.sqrt(2.0 * np.log(2.0))
    f_l = 2.0 * gamma
    return float(0.5346 * f_l + np.sqrt(0.2166 * f_l**2 + f_g**2))


@dataclass(slots=True, frozen=True)
class PeakSeed:
    """Initial center guess for one peak in a 1-D profile fit."""

    center_q: float
    height: float = 1.0


@dataclass(slots=True)
class VoigtPeak:
    """One fitted Voigt component. ``area`` is the normalized line area."""

    center_q: float
    height: float
    sigma_q: float
    gamma_q: float
    fwhm_q: float
    area: float


@dataclass(slots=True)
class MultiVoigtFit:
    """Result of :func:`fit_multi_voigt`."""

    peaks: list[VoigtPeak]
    background_order: int
    background_coefficients: np.ndarray
    background: np.ndarray
    fitted: np.ndarray
    residual: np.ndarray
    rss: float
    aicc: float
    success: bool


def find_peak_seeds(
    q: np.ndarray,
    observed: np.ndarray,
    *,
    max_peaks: int = 8,
    prominence_sigma: float = 3.0,
    min_prominence_fraction: float = 0.02,
    merge_tolerance_q: float | None = None,
) -> list[PeakSeed]:
    """Detect candidate peak centers in one 1-D profile via smoothed local maxima.

    Seeds are returned sorted by center. ``merge_tolerance_q`` defaults to two grid
    steps. Non-finite samples are replaced by the profile median before smoothing.
    """
    q = np.asarray(q, float)
    observed = np.asarray(observed, float)
    if q.ndim != 1 or observed.shape != q.shape or not np.isfinite(q).all():
        raise ValueError("q and observed must be matching finite one-dimensional arrays")
    if np.any(np.diff(q) <= 0) or max_peaks < 1 or prominence_sigma < 0:
        raise ValueError("q must increase and seed limits must be positive")
    profile = np.where(np.isfinite(observed), observed, float(np.nanmedian(observed)))
    smoothed = np.convolve(profile, [0.2, 0.6, 0.2], mode="same")
    noise = _robust_sigma(np.diff(smoothed)) / np.sqrt(2)
    maximum = max(float(np.max(smoothed)), 0.0)
    prominence = max(prominence_sigma * noise, min_prominence_fraction * maximum)
    if prominence <= 0:
        return []
    indices, properties = find_peaks(smoothed, prominence=prominence, distance=2)
    step = float(np.median(np.diff(q)))
    tolerance = 2.0 * step if merge_tolerance_q is None else float(merge_tolerance_q)
    if tolerance <= 0:
        raise ValueError("merge_tolerance_q must be positive")
    candidates = [
        PeakSeed(float(q[index]), float(value))
        for index, value in zip(indices, properties["prominences"], strict=True)
    ]
    candidates.sort(key=lambda seed: seed.height, reverse=True)
    retained: list[PeakSeed] = []
    for candidate in candidates:
        if all(abs(candidate.center_q - kept.center_q) >= tolerance for kept in retained):
            retained.append(candidate)
        if len(retained) >= max_peaks:
            break
    retained.sort(key=lambda seed: seed.center_q)
    return retained


def _aicc(rss: float, n_points: int, n_parameters: int) -> float:
    if rss <= 0:
        rss = np.finfo(float).tiny
    if n_points <= n_parameters + 1:
        return float("inf")
    aic = n_points * np.log(rss / n_points) + 2 * n_parameters
    return float(aic + 2 * n_parameters * (n_parameters + 1) / (n_points - n_parameters - 1))


def _voigt_sum(q: np.ndarray, parameters: np.ndarray, background_order: int) -> np.ndarray:
    n_peaks = (len(parameters) - (background_order + 1)) // 4
    x0 = float(np.mean(q))
    xscale = float(np.ptp(q))
    if xscale <= 0:
        raise ValueError("q window must have nonzero width")
    normalized_q = (q - x0) / xscale
    prediction = np.zeros_like(q)
    for index in range(n_peaks):
        height, center, sigma, gamma = parameters[4 * index : 4 * index + 4]
        prediction += height * voigt_profile(q - center, sigma, gamma) / voigt_profile(
            0.0, sigma, gamma
        )
    for power, coefficient in enumerate(parameters[-(background_order + 1) :]):
        prediction += coefficient * normalized_q**power
    return prediction


def fit_multi_voigt(
    q: np.ndarray,
    observed: np.ndarray,
    seeds: Sequence[PeakSeed],
    *,
    background_order: int = 2,
    center_tolerance_q: float = 0.01,
    max_nfev: int = 3000,
) -> MultiVoigtFit:
    """Fit multiple Voigt peaks plus a polynomial background on one 1-D profile.

    Seeds only provide initial centers; heights and widths are estimated from the data
    and bounded. The background is a polynomial of ``background_order`` in normalized q.
    Areas are normalized Voigt line areas (line measurements, not phase fractions).
    Non-finite ``observed`` samples are excluded before fitting.
    """
    q = np.asarray(q, float)
    observed = np.asarray(observed, float)
    if q.ndim != 1 or observed.shape != q.shape or not np.isfinite(q).all():
        raise ValueError("q and observed must be matching finite one-dimensional arrays")
    if np.any(np.diff(q) <= 0):
        raise ValueError("q must be strictly increasing")
    finite = np.isfinite(observed)
    q, observed = q[finite], observed[finite]
    if not seeds:
        raise ValueError("At least one peak seed is required")
    if background_order < 0 or center_tolerance_q <= 0 or max_nfev < 1:
        raise ValueError("invalid background_order, center_tolerance_q or max_nfev")
    n_peaks = len(seeds)
    n_parameters = 4 * n_peaks + background_order + 1
    if len(q) <= n_parameters + 1:
        raise ValueError(
            f"Too many Voigt components ({n_peaks}) for {len(q)} profile samples"
        )

    step = float(np.median(np.diff(q)))
    span = float(np.ptp(q))
    positive = observed[observed > 0]
    baseline = float(np.percentile(positive, 20)) if positive.size else 0.0
    signal_scale = max(float(np.ptp(observed)), float(np.max(np.abs(observed))), 1.0)
    sigma_min = max(step * 0.35, 1e-7)
    sigma_max = max(sigma_min * 1.1, min(span / 5, 0.02))
    gamma_min = max(step * 0.05, 1e-8)
    gamma_max = max(gamma_min * 1.1, min(span / 5, 0.02))

    initial: list[float] = []
    lower: list[float] = []
    upper: list[float] = []
    for seed in seeds:
        nearest = int(np.argmin(np.abs(q - seed.center_q)))
        height = max(float(observed[nearest] - baseline), signal_scale * 1e-5)
        initial.extend((height, seed.center_q, max(step, 0.002), max(step / 2, 0.0005)))
        lower.extend(
            (0.0, max(float(q[0]), seed.center_q - center_tolerance_q), sigma_min, gamma_min)
        )
        upper.extend(
            (
                signal_scale * 10,
                min(float(q[-1]), seed.center_q + center_tolerance_q),
                sigma_max,
                gamma_max,
            )
        )
    initial.extend([baseline] + [0.0] * background_order)
    lower.extend([-signal_scale * 10] * (background_order + 1))
    upper.extend([signal_scale * 10] * (background_order + 1))
    initial_array = np.maximum(np.asarray(initial, float), np.asarray(lower, float) + 1e-10)
    initial_array = np.minimum(initial_array, np.asarray(upper, float) - 1e-10)

    result = least_squares(
        lambda parameters: _voigt_sum(q, parameters, background_order) - observed,
        initial_array,
        bounds=(np.asarray(lower, float), np.asarray(upper, float)),
        x_scale="jac",
        max_nfev=max_nfev,
    )
    fitted = _voigt_sum(q, result.x, background_order)
    residual = observed - fitted
    rss = float(np.dot(residual, residual))
    peaks = []
    for index in range(n_peaks):
        height, center, sigma, gamma = result.x[4 * index : 4 * index + 4]
        peaks.append(
            VoigtPeak(
                center_q=float(center),
                height=float(height),
                sigma_q=float(sigma),
                gamma_q=float(gamma),
                fwhm_q=voigt_fwhm(sigma, gamma),
                area=float(height / voigt_profile(0.0, sigma, gamma)),
            )
        )
    x0 = float(np.mean(q))
    xscale = float(np.ptp(q))
    normalized_q = (q - x0) / xscale
    background_coefficients = result.x[-(background_order + 1) :]
    background = np.zeros_like(q)
    for power, coefficient in enumerate(background_coefficients):
        background += coefficient * normalized_q**power
    return MultiVoigtFit(
        peaks=peaks,
        background_order=background_order,
        background_coefficients=background_coefficients,
        background=background,
        fitted=fitted,
        residual=residual,
        rss=rss,
        aicc=_aicc(rss, len(q), len(result.x)),
        success=bool(result.success),
    )


def aicc_without_peak(
    q: np.ndarray,
    observed: np.ndarray,
    fit: MultiVoigtFit,
    peak_index: int,
    *,
    center_tolerance_q: float = 0.01,
) -> float:
    """AICc of the model refit without one fitted peak (model-selection helper).

    Lower than ``fit.aicc`` means dropping the peak is justified. With one peak left,
    only the polynomial background is refit.
    """
    q = np.asarray(q, float)
    observed = np.asarray(observed, float)
    if q.ndim != 1 or observed.shape != q.shape or not np.isfinite(q).all():
        raise ValueError("q and observed must be matching finite one-dimensional arrays")
    finite = np.isfinite(observed)
    q, observed = q[finite], observed[finite]
    if not 0 <= peak_index < len(fit.peaks):
        raise ValueError("peak_index out of range")
    if center_tolerance_q <= 0:
        raise ValueError("center_tolerance_q must be positive")

    parameters = np.concatenate(
        [
            np.array([peak.height, peak.center_q, peak.sigma_q, peak.gamma_q])
            for peak in fit.peaks
        ]
        + [fit.background_coefficients]
    )
    reduced = np.delete(parameters, np.s_[4 * peak_index : 4 * peak_index + 4])
    n_peaks = len(fit.peaks) - 1
    background_order = fit.background_order
    if n_peaks == 0:
        normalized_q = (q - float(np.mean(q))) / float(np.ptp(q))
        design = np.column_stack(
            [normalized_q**power for power in range(background_order + 1)]
        )
        coefficients, *_ = np.linalg.lstsq(design, observed, rcond=None)
        residual = observed - design @ coefficients
        return _aicc(float(np.dot(residual, residual)), len(q), design.shape[1])

    step = float(np.median(np.diff(q)))
    span = float(np.ptp(q))
    scale = max(float(np.ptp(observed)), float(np.max(np.abs(observed))), 1.0)
    components = reduced[: 4 * n_peaks].reshape(n_peaks, 4)
    order = np.argsort(components[:, 1])
    components = components[order]
    initial: list[float] = []
    lower: list[float] = []
    upper: list[float] = []
    for height, center, sigma, gamma in components:
        initial.extend((float(height), float(center), float(sigma), float(gamma)))
        lower.extend(
            (
                0.0,
                max(float(q[0]), float(center) - center_tolerance_q),
                max(step * 0.35, 1e-7),
                max(step * 0.05, 1e-8),
            )
        )
        upper.extend(
            (
                scale * 10,
                min(float(q[-1]), float(center) + center_tolerance_q),
                max(step * 0.4, min(span / 5, 0.02)),
                max(step * 0.06, min(span / 5, 0.02)),
            )
        )
    initial.extend(float(value) for value in reduced[4 * n_peaks :])
    lower.extend([-scale * 10] * (background_order + 1))
    upper.extend([scale * 10] * (background_order + 1))
    initial_array = np.maximum(np.asarray(initial, float), np.asarray(lower, float) + 1e-10)
    initial_array = np.minimum(initial_array, np.asarray(upper, float) - 1e-10)
    result = least_squares(
        lambda parameters: _voigt_sum(q, parameters, background_order) - observed,
        initial_array,
        bounds=(np.asarray(lower, float), np.asarray(upper, float)),
        x_scale="jac",
        max_nfev=2000,
    )
    residual = observed - _voigt_sum(q, result.x, background_order)
    return _aicc(float(np.dot(residual, residual)), len(q), len(result.x))
