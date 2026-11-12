"""Acquisition ordering and local line measurements for diffraction temperature series."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from ..image_io import LoadedImage, read_tiff_metadata


@dataclass(slots=True)
class TemperatureFrame:
    path: Path
    temperature_c: float
    filename_time: str
    acquired_at: datetime
    elapsed_seconds: float
    branch: str
    ramp_segment: int
    pixel_size_xy: tuple[float, float]
    exposure_seconds: float
    filename_sequence: int = 0


def discover_temperature_series(folder: str | Path) -> list[TemperatureFrame]:
    """Order images by enriched-header timestamps, never lexicographic temperature.

    Filename times have only minute precision. Full acquisition timestamps are
    required to disambiguate within-minute cooling order. No missing calibration
    or exposure is silently replaced with a guessed value.
    """
    pattern = re.compile(
        r"image_(\d{4})_(-?\d+(?:\.\d+)?)(?:_(\d+))?\.tiff?",
        re.IGNORECASE,
    )
    frames = []
    for path in Path(folder).iterdir():
        match = pattern.fullmatch(path.name)
        if not match:
            continue
        axes, metadata = read_tiff_metadata(path)
        timestamp = metadata.get("acquisition_datetime")
        calibration = LoadedImage(np.empty((1, 1)), axes).pixel_size_xy("DP")
        if timestamp is None or calibration is None:
            raise ValueError(f"{path.name}: missing acquisition timestamp or reciprocal calibration")
        # AutoScript exports a variable number of fractional digits; Python 3.10
        # accepts only three or six. Normalize to microseconds, truncating finer digits.
        timestamp = re.sub(
            r"\.(\d+)(?=[+-]|Z|$)",
            lambda match: "." + (match[1] + "000000")[:6],
            timestamp,
        )
        acquired = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if acquired.tzinfo is None:
            raise ValueError(f"{path.name}: acquisition timestamp needs an explicit timezone")
        exposure = float(metadata.get("exposure_seconds") or 0)
        if not np.isfinite(exposure) or exposure <= 0:
            raise ValueError(f"{path.name}: missing or invalid exposure time")
        frames.append(TemperatureFrame(
            path,
            float(match[2]),
            match[1],
            acquired,
            0,
            "hold",
            0,
            calibration,
            exposure,
            int(match[3] or 0),
        ))
    if not frames:
        raise ValueError("No images matching image_hhmm_temperature.tiff found")
    frames.sort(key=lambda frame: frame.acquired_at)
    if len({f.acquired_at for f in frames}) != len(frames):
        raise ValueError("Duplicate acquisition timestamps: within-minute ordering is ambiguous")
    # At an exact turn, keep the preceding ramp's label; the next step starts a segment.
    directions = np.sign(np.diff([f.temperature_c for f in frames]))
    nonzero = directions[directions != 0]
    previous = float(nonzero[0]) if len(nonzero) else 0
    segment = 0
    for index, frame in enumerate(frames):
        direction = previous if index == 0 else directions[index - 1]
        if direction == 0:
            direction = previous
        if frame.filename_sequence > 0:
            direction = -1
        if direction and previous and direction != previous:
            segment += 1
        if direction:
            previous = direction
        frame.branch = {1: "heating", -1: "cooling", 0: "hold"}[int(direction)]
        frame.ramp_segment = segment
        frame.elapsed_seconds = (frame.acquired_at - frames[0].acquired_at).total_seconds()
    return frames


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


@dataclass(slots=True)
class OrderingTransitionLocation:
    temperature_c: float
    joint_low_onset_c: float | None
    joint_low_observed: bool


def locate_ordering_transition(
    temperature: np.ndarray,
    normalized_lines: np.ndarray,
    *,
    low_threshold: float = .1,
    consecutive_points: int = 3,
) -> OrderingTransitionLocation:
    """Locate a decrease near persistent joint suppression of diagnostic lines.

    Input lines are normalized to their initial cold reference and supplied as
    (temperature, diagnostic) rows. A large earlier change in just one line cannot
    override an eventual joint low-signal state. The low threshold and local search
    interval are explicit scale choices, not a phase-fraction detection limit.
    If no sustained joint low state exists, return a derivative location with the
    support flag false; this does not establish complete loss of ordering.
    """
    from scipy import ndimage

    temperature = np.asarray(temperature, float)
    normalized_lines = np.asarray(normalized_lines, float)
    if (temperature.ndim != 1 or len(temperature) < 7
            or normalized_lines.ndim != 2 or normalized_lines.shape[0] != len(temperature)
            or normalized_lines.shape[1] < 2 or np.any(np.diff(temperature) <= 0)
            or not np.isfinite(temperature).all() or not np.isfinite(normalized_lines).all()):
        raise ValueError('Provide increasing finite temperatures and at least two diagnostic lines')
    if not 0 < low_threshold < 1 or not 1 <= consecutive_points <= len(temperature):
        raise ValueError('Invalid low-signal threshold or consecutive-point requirement')
    pilots = np.column_stack([
        ndimage.gaussian_filter1d(ndimage.median_filter(line, size=5), 1)
        for line in normalized_lines.T
    ])
    jointly_low = np.all(pilots < low_threshold, axis=1)
    starts = np.flatnonzero(np.convolve(jointly_low.astype(int),
        np.ones(consecutive_points, int), mode='valid') == consecutive_points)
    onset = float(temperature[starts[0]]) if len(starts) else None
    derivative = np.gradient(pilots.mean(axis=1), temperature)
    if onset is not None:
        selected = (temperature >= onset - 50) & (temperature <= onset + 10)
        derivative[~selected] = np.inf
    position = float(temperature[np.argmin(derivative)])
    return OrderingTransitionLocation(position, onset, onset is not None)
