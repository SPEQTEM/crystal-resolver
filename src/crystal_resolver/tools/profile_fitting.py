"""Generic line fitting on one-dimensional diffraction profiles.

Single-profile in, structured result out: these helpers are independent of any
experiment workflow and are meant to be composed by callers (or agents) that loop
over files themselves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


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
