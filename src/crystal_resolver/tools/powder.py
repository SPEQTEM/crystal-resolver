from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

import numpy as np
from optimade.adapters.structures import Structure as OptimadeStructure
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.core import Structure
from scipy import ndimage, optimize, signal

from ..models import StructureFamily


@dataclass(slots=True, frozen=True)
class PowderRingDetectionConfig:
    """Configuration for ring detection from powder diffraction / TEM FFT images.

    Defaults are prototype values and should be tuned on real microscope data.
    """

    center_search_radius_px: float | None = None
    center_coarse_step_px: float = 2.0
    center_fine_step_px: float = 0.5
    center_search_max_size: int = 384
    center_refine_rings: int = 3
    center_refine_radius_px: float | None = None
    center_ring_agreement_px: float = 2.0
    radial_bin_px: float = 1.0
    radial_smoothing_sigma: float = 1.0
    background_method: str = "gaussian"
    background_snip_half_window_fwhm: float = 3.0
    background_sigma_bins: float = 12.0
    background_sigma_fraction: float | None = None  # final profile only; center search unchanged
    background_max_peak_leakage: float | None = None  # isolated Gaussian peak-height fraction
    prominence_sigma: float = 4.0
    min_ring_distance_bins: int = 3
    min_radius_px: float = 5.0
    min_angular_coverage: float = 0.30
    angular_sectors: int = 72
    annulus_half_width_px: float = 1.5


@dataclass(slots=True, frozen=True)
class PowderRing:
    """One detected powder ring."""

    radius_px: float
    q: float | None
    d_angstrom: float | None
    intensity: float
    prominence: float
    width_px: float
    angular_coverage: float


@dataclass(slots=True)
class PowderCenterRefinement:
    """Native-pixel ring agreement audit; an unsuccessful refinement retains its seed."""

    status: str
    seed_xy: tuple[float, float]
    ring_radii_px: tuple[float, ...] = ()
    ring_centers_xy: tuple[tuple[float, float], ...] = ()
    agreeing_ring_indices: tuple[int, ...] = ()
    max_disagreement_px: float | None = None
    ring_sharpness_ratios: tuple[float, ...] = ()


@dataclass(slots=True)
class PowderRingDetectionResult:
    """Output of :func:`detect_powder_rings`."""

    image_kind: str
    center_xy: tuple[float, float]
    center_source: str
    rings: list[PowderRing]
    radial_coordinate_px: np.ndarray
    radial_coordinate_q: np.ndarray | None
    radial_profile: np.ndarray
    radial_background: np.ndarray
    radial_residual: np.ndarray
    pixel_size_xy: tuple[float, float] | None = None
    reciprocal_step_xy: tuple[float, float] | None = None
    mask: np.ndarray | None = None
    background_sigma_bins_used: float | None = None
    background_peak_fwhm_bins: float | None = None
    background_half_window_bins_used: int | None = None
    radial_counts: np.ndarray | None = None
    center_refinement: PowderCenterRefinement | None = None


@dataclass(slots=True, frozen=True)
class PowderIndexingConfig:
    """Configuration for geometric powder phase matching."""

    q_abs_tolerance: float = 0.02
    q_rel_tolerance: float = 0.03
    q_margin_fraction: float = 0.10
    min_support_rings: int = 2
    min_new_rings: int = 1
    max_solutions: int = 6
    q_range: tuple[float, float] | None = None
    use_xrd_intensities: bool = True
    profile_sigma_q: float | None = None


@dataclass(slots=True, frozen=True)
class PowderRingMatch:
    observed_ring_index: int
    observed_q: float
    predicted_q: float
    hkls: tuple[tuple[int, int, int], ...]
    error: float


@dataclass(slots=True)
class PowderPhaseHypothesis:
    phase_index: int
    phase_label: str
    formula: str | None
    matches: list[PowderRingMatch]
    rms_q_error: float
    normalized_rms_error: float
    matched_fraction: float
    score: float
    intensity_similarity: float = 0.0
    predicted_intensity_coverage: float = 0.0
    observed_intensity_coverage: float = 0.0
    intensity_f1: float = 0.0

    @property
    def support_rings(self) -> int:
        return len(self.matches)

    @property
    def matched_ring_indices(self) -> frozenset[int]:
        return frozenset(match.observed_ring_index for match in self.matches)


@dataclass(slots=True)
class PowderIndexingResult:
    hypotheses: list[PowderPhaseHypothesis]
    solutions: list[PowderPhaseHypothesis]
    unassigned_ring_indices: tuple[int, ...]


@dataclass(slots=True, frozen=True)
class _Phase:
    label: str
    formula: str | None
    structure: Structure
    source: Any


@dataclass(slots=True, frozen=True)
class PredictedReflection:
    """One predicted powder reflection of a structure.

    ``q`` is in Å⁻¹, ``hkls`` lists the contributing Miller indices, and ``intensity``
    is the approximate XRD-prior relative intensity (not a dynamical electron-
    diffraction calculation).
    """

    q: float
    hkls: tuple[tuple[int, int, int], ...]
    intensity: float = 1.0


def _validate_image(image: np.ndarray) -> np.ndarray:
    data = np.asarray(image)
    if data.ndim != 2:
        raise ValueError("image must be a 2D numpy array")
    if data.size == 0:
        raise ValueError("image must not be empty")
    data = np.asarray(data, dtype=float)
    finite = np.isfinite(data)
    if not finite.any():
        raise ValueError("image contains no finite values")
    if not finite.all():
        data = data.copy()
        data[~finite] = np.nanmedian(data[finite])
    return data


def _normalize_pixel_size(
    pixel_size: float | tuple[float, float] | None,
) -> tuple[float, float] | None:
    if pixel_size is None:
        return None
    if np.isscalar(pixel_size):
        value = float(pixel_size)
        values = (value, value)
    else:
        if len(pixel_size) != 2:
            raise ValueError("pixel_size must be a scalar or (x, y) pair")
        values = (float(pixel_size[0]), float(pixel_size[1]))
    if values[0] <= 0 or values[1] <= 0:
        raise ValueError("pixel_size values must be positive")
    return values


def _prepare_image(
    image: np.ndarray,
    image_kind: str,
) -> tuple[np.ndarray, tuple[float, float], str]:
    kind = image_kind.upper()
    if kind not in {"TEM", "DP"}:
        raise ValueError("image_kind must be 'TEM' or 'DP'")
    if kind == "TEM":
        centered = image - np.mean(image)
        wy = np.hanning(image.shape[0])
        wx = np.hanning(image.shape[1])
        spectrum = np.abs(np.fft.fftshift(np.fft.fft2(centered * wy[:, None] * wx[None, :])))
        center = (float(image.shape[1] // 2), float(image.shape[0] // 2))
        return spectrum, center, "fft_origin"
    center = ((image.shape[1] - 1) / 2.0, (image.shape[0] - 1) / 2.0)
    return image, center, "image_center"


def _reciprocal_steps(
    image_kind: str,
    image_shape: tuple[int, int],
    pixel_size_xy: tuple[float, float] | None,
) -> tuple[float, float] | None:
    if pixel_size_xy is None:
        return None
    sx, sy = pixel_size_xy
    h, w = image_shape
    if image_kind.upper() == "TEM":
        return 1.0 / (w * sx), 1.0 / (h * sy)
    return sx, sy


def _robust_sigma(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med)))
    return 1.4826 * mad if mad > 0 else float(np.std(finite))


def _winsorize(image: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    valid = np.isfinite(image)
    if mask is not None:
        valid &= ~mask
    values = image[valid]
    if values.size == 0:
        raise ValueError("mask excludes every image pixel")
    lo, hi = np.percentile(values, [0.5, 99.5])
    return np.clip(image, lo, hi)


def _radius_map(
    shape: tuple[int, int],
    center_xy: tuple[float, float],
    reciprocal_step_xy: tuple[float, float] | None,
) -> tuple[np.ndarray, float]:
    """Radius of every pixel from ``center_xy`` (pixels, or Å⁻¹ with ``reciprocal_step_xy``).

    Cached: ring detection asks for the same map once per candidate ring, and on a 4096² pattern
    rebuilding it each time took most of the run. The returned array is read-only.
    """
    return _radius_map_cached(
        tuple(int(n) for n in shape),
        (float(center_xy[0]), float(center_xy[1])),
        None
        if reciprocal_step_xy is None
        else (float(reciprocal_step_xy[0]), float(reciprocal_step_xy[1])),
    )


@lru_cache(maxsize=2)
def _radius_map_cached(
    shape: tuple[int, int],
    center_xy: tuple[float, float],
    reciprocal_step_xy: tuple[float, float] | None,
) -> tuple[np.ndarray, float]:
    radius, effective_step = _build_radius_map(shape, center_xy, reciprocal_step_xy)
    radius.setflags(write=False)
    return radius, effective_step


def _build_radius_map(
    shape: tuple[int, int],
    center_xy: tuple[float, float],
    reciprocal_step_xy: tuple[float, float] | None,
) -> tuple[np.ndarray, float]:
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    cx, cy = center_xy
    dx = xx - cx
    dy = yy - cy
    if reciprocal_step_xy is None:
        return np.hypot(dx, dy), 1.0
    qx_step, qy_step = reciprocal_step_xy
    q_radius = np.hypot(dx * qx_step, dy * qy_step)
    effective_step = float(np.sqrt(abs(qx_step * qy_step)))
    return q_radius, effective_step


def _radial_mean_profile(
    image: np.ndarray,
    center_xy: tuple[float, float],
    *,
    mask: np.ndarray | None,
    reciprocal_step_xy: tuple[float, float] | None,
    radial_bin_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    radius, effective_step = _radius_map(image.shape, center_xy, reciprocal_step_xy)
    bin_width = radial_bin_px * effective_step
    bins = np.floor(radius / bin_width).astype(int)

    valid = np.isfinite(image)
    if mask is not None:
        valid &= ~mask
    if not np.any(valid):
        raise ValueError("mask excludes every image pixel")
    max_bin = int(np.max(bins[valid]))

    flat_bins = bins[valid].ravel()
    flat_values = image[valid].ravel()
    sums = np.bincount(flat_bins, weights=flat_values, minlength=max_bin + 1)
    counts = np.bincount(flat_bins, minlength=max_bin + 1)
    profile = np.divide(
        sums,
        counts,
        out=np.zeros_like(sums, dtype=float),
        where=counts > 0,
    )
    coordinate = (np.arange(len(profile), dtype=float) + 0.5) * bin_width
    return coordinate, profile, counts.astype(float), effective_step


def _profile_sharpness(profile: np.ndarray, config: PowderRingDetectionConfig) -> float:
    if profile.size < 8:
        return -np.inf
    smooth = ndimage.gaussian_filter1d(profile, config.radial_smoothing_sigma)
    background = ndimage.gaussian_filter1d(smooth, config.background_sigma_bins)
    residual = smooth - background
    derivative = np.diff(residual)
    # Image intensities are fixed across candidate centers. Normalizing each
    # candidate by its own residual amplifies weak, mostly background profiles.
    return float(np.mean(np.square(derivative)))


def _estimate_radial_background(
    smooth: np.ndarray,
    config: PowderRingDetectionConfig,
) -> tuple[np.ndarray, float, float | None]:
    """Estimate the final background; never used by the diffraction-center objective.

    For an isolated Gaussian of standard deviation s, convolution with a normalized
    Gaussian of width b retains s / sqrt(s**2 + b**2) of its peak height. Solve for b
    using a robust measured peak FWHM and a requested leakage fraction. This describes
    filter scale separation, not a physical scattering law or a bound for dense peaks.
    For SNIP, return the maximum clipping half-window in bins instead of Gaussian sigma;
    it is set directly from the measured FWHM, with the fixed-bin fallback if absent.
    """
    if config.background_method not in {"gaussian", "snip"}:
        raise ValueError("background_method must be 'gaussian' or 'snip'")
    sigma = config.background_sigma_bins
    fwhm = None
    leakage = config.background_max_peak_leakage
    if leakage is not None and config.background_sigma_fraction is not None:
        raise ValueError("Choose either background_max_peak_leakage or background_sigma_fraction")
    if leakage is not None or config.background_method == "snip":
        if leakage is not None and (not np.isfinite(leakage) or not 0 < leakage < 1):
            raise ValueError("background_max_peak_leakage must be in (0, 1)")
        # Use local high-pass noise to locate peaks, then measure their half-prominence
        # widths in the original smoothed profile, not the background-subtracted pilot.
        pilot = smooth - ndimage.gaussian_filter1d(smooth, config.background_sigma_bins)
        noise = _robust_sigma(pilot)
        peaks, _ = signal.find_peaks(
            smooth,
            prominence=config.prominence_sigma * max(noise, np.finfo(float).eps),
            distance=config.min_ring_distance_bins,
        )
        peaks = peaks[peaks >= int(np.ceil(config.min_radius_px / config.radial_bin_px))]
        if len(peaks):
            widths = signal.peak_widths(smooth, peaks, rel_height=0.5)[0]
            widths = widths[np.isfinite(widths) & (widths >= 2)]
            if len(widths):
                # Exclude diffuse halos and occasional merged features using a robust
                # relative cutoff rather than a calibrated or fixed-pixel width.
                widths = widths[widths <= 3 * np.median(widths)]
                fwhm = float(np.median(widths))
                peak_sigma = fwhm / np.sqrt(8 * np.log(2))
                if leakage is not None:
                    sigma = float(peak_sigma * np.sqrt(leakage**-2 - 1))
        # No resolvable peaks: retain the explicit fixed-bin fallback and report None.
    elif config.background_sigma_fraction is not None:
        if not 0 < config.background_sigma_fraction <= 1:
            raise ValueError("background_sigma_fraction must be in (0, 1]")
        sigma = config.background_sigma_fraction * len(smooth)
    if config.background_method == "snip":
        factor = config.background_snip_half_window_fwhm
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError("background_snip_half_window_fwhm must be positive")
        half_window = max(1, int(np.ceil(factor * fwhm if fwhm else config.background_sigma_bins)))
        half_window = min(half_window, max(1, (len(smooth) - 1) // 2))
        # Second-order SNIP, decreasing windows: clip positive peaks to the mean
        # of their neighbours. Convex declining continua survive this operation.
        # See ROOT TSpectrum / pybaselines SNIP documentation. No new dependency.
        background = smooth.copy()
        for width in range(half_window, 0, -1):
            padded = np.pad(background, width, mode="edge")
            neighbours = (padded[: -2 * width] + padded[2 * width :]) / 2
            background = np.minimum(background, neighbours)
        background = ndimage.gaussian_filter1d(background, config.radial_smoothing_sigma)
        return background, float(half_window), fwhm
    return ndimage.gaussian_filter1d(smooth, sigma), float(sigma), fwhm


def _search_center_on_image(
    image: np.ndarray,
    initial_center: tuple[float, float],
    *,
    mask: np.ndarray | None,
    reciprocal_step_xy: tuple[float, float] | None,
    search_radius: float,
    coarse_step: float,
    fine_step: float,
    config: PowderRingDetectionConfig,
) -> tuple[float, float]:
    cx0, cy0 = initial_center
    fine_radius = max(coarse_step, 2.0 * fine_step)
    margin = search_radius + fine_radius
    sx, sy = reciprocal_step_xy or (1.0, 1.0)
    # Compare the same fully contained radial interval for every candidate center.
    # Sparse corner bins otherwise produce sharp truncation artifacts that can beat
    # the real rings, particularly when the beam-stop mask changes their occupancy.
    max_radius = min(
        (cx0 - margin) * sx,
        (image.shape[1] - 1 - cx0 - margin) * sx,
        (cy0 - margin) * sy,
        (image.shape[0] - 1 - cy0 - margin) * sy,
    )

    def evaluate(cx: float, cy: float) -> float:
        coordinate, profile, counts, _ = _radial_mean_profile(
            image,
            (cx, cy),
            mask=mask,
            reciprocal_step_xy=reciprocal_step_xy,
            radial_bin_px=config.radial_bin_px,
        )
        step = np.sqrt(sx * sy)
        selected = (
            (coordinate >= config.min_radius_px * step) & (coordinate <= max_radius) & (counts > 0)
        )
        return _profile_sharpness(profile[selected], config)

    best = (cx0, cy0)
    best_score = evaluate(*best)
    offsets = np.arange(-search_radius, search_radius + 0.5 * coarse_step, coarse_step)
    for dy in offsets:
        for dx in offsets:
            candidate = (cx0 + float(dx), cy0 + float(dy))
            score = evaluate(*candidate)
            if score > best_score:
                best_score = score
                best = candidate

    offsets = np.arange(-fine_radius, fine_radius + 0.5 * fine_step, fine_step)
    bx, by = best
    for dy in offsets:
        for dx in offsets:
            candidate = (bx + float(dx), by + float(dy))
            score = evaluate(*candidate)
            if score > best_score:
                best_score = score
                best = candidate
    return float(best[0]), float(best[1])


def _search_dp_center(
    image: np.ndarray,
    initial_center: tuple[float, float],
    *,
    mask: np.ndarray | None,
    reciprocal_step_xy: tuple[float, float] | None,
    config: PowderRingDetectionConfig,
) -> tuple[float, float]:
    """Search the powder center on a bounded, downsampled image for predictable cost."""

    max_size = max(64, int(config.center_search_max_size))
    stride = max(1, int(np.ceil(max(image.shape) / max_size)))
    if stride > 1:
        sigma = max(0.5, 0.4 * stride)
        if mask is None:
            work = ndimage.gaussian_filter(image, sigma=sigma)[::stride, ::stride]
            work_mask = None
        else:
            # Normalized convolution: hidden beam-stop intensities must not leak out.
            weights = ndimage.gaussian_filter((~mask).astype(float), sigma=sigma)
            sums = ndimage.gaussian_filter(np.where(mask, 0.0, image), sigma=sigma)
            work = np.divide(sums, weights, out=np.zeros_like(sums), where=weights > 0)
            work = work[::stride, ::stride]
            work_mask = mask[::stride, ::stride] | (weights[::stride, ::stride] < 0.5)
        work_center = (initial_center[0] / stride, initial_center[1] / stride)
        work_steps = (
            tuple(value * stride for value in reciprocal_step_xy)
            if reciprocal_step_xy is not None
            else None
        )
    else:
        work = image
        work_mask = mask
        work_center = initial_center
        work_steps = reciprocal_step_xy

    if config.center_search_radius_px is None:
        search_radius = max(3.0, 0.03 * min(image.shape)) / stride
    else:
        search_radius = max(1.0, config.center_search_radius_px / stride)
    coarse_step = max(1.0, config.center_coarse_step_px / stride)
    fine_step = max(0.25, config.center_fine_step_px / stride)

    center = _search_center_on_image(
        work,
        work_center,
        mask=work_mask,
        reciprocal_step_xy=work_steps,
        search_radius=search_radius,
        coarse_step=coarse_step,
        fine_step=fine_step,
        config=replace(config, min_radius_px=config.min_radius_px / stride),
    )
    return float(center[0] * stride), float(center[1] * stride)


def _refine_dp_center(
    image: np.ndarray,
    seed: tuple[float, float],
    *,
    mask: np.ndarray | None,
    reciprocal_step_xy: tuple[float, float] | None,
    config: PowderRingDetectionConfig,
) -> tuple[tuple[float, float], PowderCenterRefinement]:
    """Sharpen up to three fixed annuli equally and require independent center agreement.

    Ring selection and intensity scales are fixed at the seed, never reselected during
    optimization. Linear radial deposition gives a continuous native-pixel objective.
    Two agreeing rings are required; a single bright feature cannot refine the center.
    """
    audit = PowderCenterRefinement("insufficient_rings", seed)
    if config.center_refine_rings == 0:
        audit.status = "disabled"
        return seed, audit
    if config.center_refine_rings < 2 or config.center_ring_agreement_px <= 0:
        raise ValueError("Center refinement requires at least two rings and positive agreement")
    radius_limit = config.center_refine_radius_px
    if radius_limit is None:
        radius_limit = max(
            3.0, 2 * np.ceil(max(image.shape) / max(64, config.center_search_max_size))
        )
    if not np.isfinite(radius_limit) or radius_limit <= 0:
        raise ValueError("center_refine_radius_px must be positive")
    coordinate, profile, counts, step = _radial_mean_profile(
        image,
        seed,
        mask=mask,
        reciprocal_step_xy=reciprocal_step_xy,
        radial_bin_px=config.radial_bin_px,
    )
    valid = counts > 0
    filled = np.interp(np.arange(len(profile)), np.flatnonzero(valid), profile[valid])
    smooth = ndimage.gaussian_filter1d(filled, 1)
    background = ndimage.gaussian_filter1d(smooth, config.background_sigma_bins)
    residual = smooth - background
    noise = _robust_sigma(np.diff(residual)) / np.sqrt(2)
    peaks, props = signal.find_peaks(
        residual,
        # A slightly permissive pilot keeps a broad bright ring's tails from hiding
        # weaker rings. Angular support and independent-center agreement follow.
        prominence=max(min(config.prominence_sigma, 3.0) * noise, np.finfo(float).eps),
        distance=max(3, config.min_ring_distance_bins),
    )
    if not len(peaks):
        return seed, audit
    widths = signal.peak_widths(residual, peaks)[0] * config.radial_bin_px
    sx, sy = reciprocal_step_xy or (1.0, 1.0)
    metric = np.array([sx, sy]) / step
    yy, xx = np.indices(image.shape)
    radial = np.hypot((xx - seed[0]) * metric[0], (yy - seed[1]) * metric[1])
    usable = np.isfinite(image) if mask is None else np.isfinite(image) & ~mask
    edge = min(
        seed[0] * metric[0],
        (image.shape[1] - 1 - seed[0]) * metric[0],
        seed[1] * metric[1],
        (image.shape[0] - 1 - seed[1]) * metric[1],
    )
    ring_scores, radii, windows = [], [], []
    max_shift = radius_limit * np.linalg.norm(metric)
    for j in np.argsort(props["prominences"])[::-1]:
        peak = peaks[j]
        radius = coordinate[peak] / step
        half_window = max(4.0, 1.5 * widths[j])
        if (
            radius - half_window - max_shift < config.min_radius_px
            or radius + half_window + max_shift >= edge
        ):
            continue
        if any(abs(radius - r) < half_window + w for r, w in zip(radii, windows)):
            continue
        side = int(np.ceil(half_window / config.radial_bin_px))
        local_baseline = 0.5 * (
            smooth[max(0, peak - side)] + smooth[min(len(smooth) - 1, peak + side)]
        )
        coverage = _angular_coverage(
            image,
            seed,
            coordinate[peak],
            reciprocal_step_xy=reciprocal_step_xy,
            effective_step=step,
            mask=mask,
            baseline=float(min(background[peak], local_baseline)),
            prominence=float(props["prominences"][j]),
            config=replace(
                config, annulus_half_width_px=max(config.annulus_half_width_px, widths[j] / 2)
            ),
        )
        if coverage < config.min_angular_coverage:
            continue
        lo = np.floor(radius - half_window)
        n_bins = int(np.ceil(2 * half_window)) + 1
        pixels = usable & (np.abs(radial - radius) <= half_window + max_shift + 3)
        px, py, intensity = xx[pixels], yy[pixels], image[pixels]
        # Fixed scale per ring: a brighter ring must not acquire more voting power.
        scale = max(float(props["prominences"][j]) ** 2, np.finfo(float).eps)

        def score(center, px=px, py=py, intensity=intensity, lo=lo, n_bins=n_bins, scale=scale):
            r = np.hypot((px - center[0]) * metric[0], (py - center[1]) * metric[1]) - lo
            lower = np.floor(r).astype(int)
            fraction = r - lower
            sums, occupancy = np.zeros(n_bins), np.zeros(n_bins)
            for bins, weights in ((lower, 1 - fraction), (lower + 1, fraction)):
                keep = (bins >= 0) & (bins < n_bins)
                sums += np.bincount(
                    bins[keep], weights=intensity[keep] * weights[keep], minlength=n_bins
                )
                occupancy += np.bincount(bins[keep], weights=weights[keep], minlength=n_bins)
            if np.any(occupancy < 2):
                return -np.inf
            local = sums / occupancy
            # Remove a local linear baseline rather than a shared global background.
            baseline = np.linspace(np.mean(local[:2]), np.mean(local[-2:]), n_bins)
            signal_ = ndimage.gaussian_filter1d(local - baseline, 1)
            return float(np.mean(np.diff(signal_) ** 2) / scale)

        reference = score(seed)
        if not np.isfinite(reference) or reference <= 0:
            continue
        ring_scores.append(lambda c, score=score, reference=reference: score(c) / reference)
        radii.append(float(radius))
        windows.append(half_window)
        if len(radii) >= config.center_refine_rings:
            break
    audit.ring_radii_px = tuple(radii)
    if len(radii) < 2:
        return seed, audit
    bounds = [(value - radius_limit, value + radius_limit) for value in seed]

    def maximize(score, start):
        result = optimize.minimize(
            lambda c: -score(c),
            start,
            method="Powell",
            bounds=bounds,
            options={"xtol": 0.02, "ftol": 1e-5, "maxiter": 35},
        )
        if (
            not result.success
            or not np.isfinite(result.fun)
            or np.any(np.abs(result.x - np.asarray(seed)) >= radius_limit - 0.05)
        ):
            return None
        return result.x

    centers = [maximize(score, seed) for score in ring_scores]
    audit.ring_centers_xy = tuple(tuple(c) if c is not None else (np.nan, np.nan) for c in centers)
    good = [i for i, c in enumerate(centers) if c is not None]
    audit.status = "rings_disagree"
    if len(good) < 2:
        return seed, audit
    distances = {
        (i, j): float(np.linalg.norm(centers[i] - centers[j])) for i in good for j in good if i < j
    }
    audit.max_disagreement_px = max(distances.values())
    pair = min(distances, key=distances.get)
    if distances[pair] > config.center_ring_agreement_px:
        return seed, audit
    agreeing = list(pair)
    for i in good:
        if i not in agreeing and all(
            np.linalg.norm(centers[i] - centers[j]) <= config.center_ring_agreement_px
            for j in agreeing
        ):
            agreeing.append(i)

    # Mean of equally scaled sharpness terms for the agreeing annuli only.
    def joint(c):
        return float(np.mean([ring_scores[i](c) for i in agreeing]))

    center = maximize(joint, np.mean([centers[i] for i in agreeing], axis=0))
    if center is None or any(
        np.linalg.norm(center - centers[i]) > config.center_ring_agreement_px
        or ring_scores[i](center) < 0.99
        for i in agreeing
    ):
        return seed, audit
    audit.status = "accepted" if len(agreeing) == len(radii) else "accepted_subset"
    audit.agreeing_ring_indices = tuple(sorted(agreeing))
    audit.ring_sharpness_ratios = tuple(float(score(center)) for score in ring_scores)
    return (float(center[0]), float(center[1])), audit


def _angular_coverage(
    image: np.ndarray,
    center_xy: tuple[float, float],
    radius_coordinate: float,
    *,
    reciprocal_step_xy: tuple[float, float] | None,
    effective_step: float,
    mask: np.ndarray | None,
    baseline: float,
    prominence: float,
    config: PowderRingDetectionConfig,
) -> float:
    radius_map, _ = _radius_map(image.shape, center_xy, reciprocal_step_xy)
    half_width = config.annulus_half_width_px * effective_step
    annulus = np.abs(radius_map - radius_coordinate) <= half_width
    if mask is not None:
        annulus &= ~mask
    if not np.any(annulus):
        return 0.0

    yy, xx = np.nonzero(annulus)
    theta = np.mod(np.arctan2(yy - center_xy[1], xx - center_xy[0]), 2.0 * np.pi)
    sector = np.floor(theta / (2.0 * np.pi) * config.angular_sectors).astype(int)
    values = image[yy, xx]
    threshold = baseline + 0.25 * prominence

    visible = 0
    active = 0
    for sector_index in range(config.angular_sectors):
        selected = sector == sector_index
        if np.count_nonzero(selected) < 2:
            continue
        visible += 1
        if float(np.median(values[selected])) > threshold:
            active += 1
    return active / visible if visible else 0.0


def detect_powder_rings(
    image: np.ndarray,
    image_kind: str,
    *,
    pixel_size: float | tuple[float, float] | None = None,
    center_xy: tuple[float, float] | None = None,
    mask: np.ndarray | None = None,
    config: PowderRingDetectionConfig | None = None,
) -> PowderRingDetectionResult:
    """Detect continuous/fragmented powder rings without relying on local spot maxima.

    ``TEM`` inputs are Fourier transformed internally and use real-space ``pixel_size`` in
    Å/pixel. ``DP`` inputs are used directly and interpret ``pixel_size`` as reciprocal
    sampling in Å⁻¹/pixel. A mask marks inaccessible pixels (beam stop, detector defects,
    etc.); masked angular sectors simply do not contribute to radial integration.

    In DP mode, if ``center_xy`` is omitted, a broad radial-sharpness search is followed
    by native-pixel refinement on up to three strong rings with balanced contributions.
    At least two independent ring centers must agree; otherwise the broad-search seed
    is retained. ``center_refinement`` reports the selected rings and agreement status.
    """

    config = config or PowderRingDetectionConfig()
    data = _validate_image(image)
    kind = image_kind.upper()
    analysis, default_center, center_source = _prepare_image(data, kind)
    pixel_size_xy = _normalize_pixel_size(pixel_size)
    reciprocal_step_xy = _reciprocal_steps(kind, data.shape, pixel_size_xy)

    effective_mask: np.ndarray | None = None
    if mask is not None:
        effective_mask = np.asarray(mask, dtype=bool)
        if effective_mask.shape != analysis.shape:
            raise ValueError("mask must have the same shape as the analyzed image")

    clipped = _winsorize(analysis, effective_mask)
    refinement = None
    if kind == "TEM":
        center = default_center
    elif center_xy is not None:
        center = (float(center_xy[0]), float(center_xy[1]))
        center_source = "provided"
    else:
        center = _search_dp_center(
            clipped,
            default_center,
            mask=effective_mask,
            reciprocal_step_xy=reciprocal_step_xy,
            config=config,
        )
        center, refinement = _refine_dp_center(
            clipped,
            center,
            mask=effective_mask,
            reciprocal_step_xy=reciprocal_step_xy,
            config=config,
        )
        center_source = "radial_sharpness"

    coordinate, profile, counts, effective_step = _radial_mean_profile(
        clipped,
        center,
        mask=effective_mask,
        reciprocal_step_xy=reciprocal_step_xy,
        radial_bin_px=config.radial_bin_px,
    )
    background_input = profile
    if config.background_method == "snip":
        # Empty masked annuli are missing observations, not zero-intensity background.
        valid = counts > 0
        background_input = np.interp(np.arange(len(profile)), np.flatnonzero(valid), profile[valid])
    smooth = ndimage.gaussian_filter1d(background_input, config.radial_smoothing_sigma)
    background, background_sigma, background_fwhm = _estimate_radial_background(smooth, config)
    residual = smooth - background
    # A broad baseline leaves slow variations in the residual. Estimate noise from
    # the original local high-pass scale so those variations do not hide weak peaks.
    noise_residual = residual
    if (
        config.background_sigma_fraction is not None
        or config.background_max_peak_leakage is not None
        or config.background_method == "snip"
    ):
        noise_residual = smooth - ndimage.gaussian_filter1d(smooth, config.background_sigma_bins)
    sigma = _robust_sigma(noise_residual)
    min_prominence = config.prominence_sigma * max(sigma, np.finfo(float).eps)

    min_bin = int(np.ceil(config.min_radius_px / config.radial_bin_px))
    peak_indices, properties = signal.find_peaks(
        residual,
        prominence=min_prominence,
        distance=config.min_ring_distance_bins,
    )
    # Filter after detection: inserting -inf at the cutoff creates artificial peaks.
    retained = peak_indices >= min_bin
    peak_indices = peak_indices[retained]
    properties = {key: value[retained] for key, value in properties.items()}
    widths = (
        signal.peak_widths(residual, peak_indices, rel_height=0.5)[0] if len(peak_indices) else []
    )

    rings: list[PowderRing] = []
    for position, peak_index in enumerate(peak_indices):
        offset = 0.0
        if 0 < peak_index < len(residual) - 1:
            left, middle, right = residual[peak_index - 1 : peak_index + 2]
            curvature = left - 2.0 * middle + right
            if curvature < 0:
                offset = float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))
        radial_value = float(
            coordinate[peak_index] + offset * config.radial_bin_px * effective_step
        )
        prominence = float(properties["prominences"][position])
        coverage = _angular_coverage(
            clipped,
            center,
            radial_value,
            reciprocal_step_xy=reciprocal_step_xy,
            effective_step=effective_step,
            mask=effective_mask,
            baseline=float(background[peak_index]),
            prominence=prominence,
            config=config,
        )
        if coverage < config.min_angular_coverage:
            continue

        if reciprocal_step_xy is None:
            radius_px = radial_value
            q = None
            d = None
        else:
            q = radial_value
            d = 1.0 / q if q > 0 else None
            radius_px = radial_value / effective_step

        rings.append(
            PowderRing(
                radius_px=float(radius_px),
                q=q,
                d_angstrom=d,
                intensity=float(smooth[peak_index]),
                prominence=prominence,
                width_px=float(widths[position] * config.radial_bin_px),
                angular_coverage=float(coverage),
            )
        )

    rings.sort(key=lambda ring: ring.radius_px)
    radial_coordinate_px = coordinate / effective_step
    radial_coordinate_q = coordinate if reciprocal_step_xy is not None else None
    return PowderRingDetectionResult(
        image_kind=kind,
        center_xy=center,
        center_source=center_source,
        rings=rings,
        radial_coordinate_px=radial_coordinate_px,
        radial_coordinate_q=radial_coordinate_q,
        radial_profile=profile,
        radial_background=background,
        radial_residual=residual,
        pixel_size_xy=pixel_size_xy,
        reciprocal_step_xy=reciprocal_step_xy,
        mask=effective_mask,
        background_sigma_bins_used=background_sigma
        if config.background_method == "gaussian"
        else None,
        background_half_window_bins_used=int(background_sigma)
        if config.background_method == "snip"
        else None,
        radial_counts=counts,
        center_refinement=refinement,
        background_peak_fwhm_bins=background_fwhm,
    )


@dataclass(slots=True)
class RadialProfile:
    """Radially integrated profile of one diffraction/TEM image.

    ``coordinate_px`` is always present; ``coordinate_q`` (Å⁻¹) is present only when
    ``pixel_size`` was supplied to :func:`radial_profile`.
    """

    image_kind: str
    center_xy: tuple[float, float]
    pixel_size_xy: tuple[float, float] | None
    reciprocal_step_xy: tuple[float, float] | None
    radial_bin_px: float
    coordinate_px: np.ndarray
    coordinate_q: np.ndarray | None
    profile: np.ndarray
    counts: np.ndarray


def radial_profile(
    image: np.ndarray,
    center_xy: tuple[float, float] | None = None,
    *,
    image_kind: str = "DP",
    pixel_size: float | tuple[float, float] | None = None,
    mask: np.ndarray | None = None,
    radial_bin_px: float = 1.0,
) -> RadialProfile:
    """Radially integrate one TEM or DP image around ``center_xy``.

    ``TEM`` inputs are Fourier transformed internally (mean removal, Hann window,
    exact FFT origin); ``DP`` inputs are used directly and default to the image center.
    ``pixel_size`` is real-space sampling in Å/pixel for TEM and reciprocal sampling in
    Å⁻¹/pixel for DP, scalar or ``(x, y)``. Masked pixels (beam stop, detector defects)
    are excluded from binning. Unlike :func:`detect_powder_rings`, this never searches
    for the center: pass ``center_xy`` explicitly when it matters.
    """
    data = _validate_image(image)
    kind = image_kind.upper()
    analysis, default_center, _ = _prepare_image(data, kind)
    if center_xy is None:
        center = default_center
    else:
        center = (float(center_xy[0]), float(center_xy[1]))
    if not (np.isfinite(center[0]) and np.isfinite(center[1])):
        raise ValueError("center_xy must be finite")
    if not np.isfinite(radial_bin_px) or radial_bin_px <= 0:
        raise ValueError("radial_bin_px must be finite and positive")
    pixel_size_xy = _normalize_pixel_size(pixel_size)
    steps = _reciprocal_steps(kind, data.shape, pixel_size_xy)
    effective_mask: np.ndarray | None = None
    if mask is not None:
        effective_mask = np.asarray(mask, dtype=bool)
        if effective_mask.shape != analysis.shape:
            raise ValueError("mask must have the same shape as the analyzed image")
    coordinate, profile, counts, effective_step = _radial_mean_profile(
        analysis,
        center,
        mask=effective_mask,
        reciprocal_step_xy=steps,
        radial_bin_px=radial_bin_px,
    )
    return RadialProfile(
        image_kind=kind,
        center_xy=center,
        pixel_size_xy=pixel_size_xy,
        reciprocal_step_xy=steps,
        radial_bin_px=radial_bin_px,
        coordinate_px=coordinate / effective_step,
        coordinate_q=coordinate if steps is not None else None,
        profile=profile,
        counts=counts,
    )


def _polish_center_sharpness(
    image: np.ndarray,
    seed: tuple[float, float],
    *,
    mask: np.ndarray | None,
    reciprocal_step_xy: tuple[float, float] | None,
    config: PowderRingDetectionConfig,
    stride: int = 2,
    maxiter: int = 80,
) -> tuple[float, float]:
    """Continuous Nelder-Mead polish of the radial-sharpness objective.

    Removes the quantization of the grid search by refining the same sharpness
    objective continuously on a lightly downsampled image, bounded to +/-3 px
    (downsampled units) around the seed.
    """
    sigma = max(0.5, 0.4 * stride)
    if mask is None:
        work = ndimage.gaussian_filter(image, sigma=sigma)[::stride, ::stride]
        work_mask = None
    else:
        weights = ndimage.gaussian_filter((~mask).astype(float), sigma=sigma)
        sums = ndimage.gaussian_filter(np.where(mask, 0.0, image), sigma=sigma)
        work = np.divide(sums, weights, out=np.zeros_like(sums), where=weights > 0)
        work = work[::stride, ::stride]
        work_mask = mask[::stride, ::stride] | (weights[::stride, ::stride] < 0.5)
    work_steps = (
        tuple(value * stride for value in reciprocal_step_xy)
        if reciprocal_step_xy is not None
        else None
    )
    x0 = np.array([seed[0] / stride, seed[1] / stride])

    def sharp(c: np.ndarray) -> float:
        coordinate, profile, counts, step = _radial_mean_profile(
            work,
            (float(c[0]), float(c[1])),
            mask=work_mask,
            reciprocal_step_xy=work_steps,
            radial_bin_px=config.radial_bin_px,
        )
        selected = (coordinate >= config.min_radius_px * step) & (counts > 0)
        return _profile_sharpness(profile[selected], config)

    def negate(p: np.ndarray) -> float:
        if abs(p[0] - x0[0]) > 3 or abs(p[1] - x0[1]) > 3:
            return 1e9
        return -sharp(p)

    result = optimize.minimize(
        negate, x0, method="Nelder-Mead", options={"maxiter": maxiter, "xatol": 1e-4, "fatol": 1e-7}
    )
    return (float(result.x[0]) * stride, float(result.x[1]) * stride)


@dataclass(slots=True)
class CenterRefinementResult:
    """Output of :func:`refine_center`."""

    image_kind: str
    center_xy: tuple[float, float]
    center_source: str
    refinement: PowderCenterRefinement | None


def refine_center(
    image: np.ndarray,
    seed_xy: tuple[float, float] | None = None,
    *,
    image_kind: str = "DP",
    pixel_size: float | tuple[float, float] | None = None,
    mask: np.ndarray | None = None,
    config: PowderRingDetectionConfig | None = None,
) -> CenterRefinementResult:
    """Locate and subpixel-refine the diffraction center of one image.

    ``TEM`` inputs return the exact FFT origin. ``DP`` inputs use ``seed_xy`` when
    given, otherwise a bounded coarse sharpness search; the seed is then refined at
    native pixel resolution by the ring-agreement method (see ``refinement`` for the
    audit: up to ``center_refine_rings`` strong rings are optimized independently and
    must agree within ``center_ring_agreement_px``).
    """
    data = _validate_image(image)
    kind = image_kind.upper()
    analysis, default_center, center_source = _prepare_image(data, kind)
    config = config or PowderRingDetectionConfig()
    pixel_size_xy = _normalize_pixel_size(pixel_size)
    steps = _reciprocal_steps(kind, data.shape, pixel_size_xy)
    effective_mask: np.ndarray | None = None
    if mask is not None:
        effective_mask = np.asarray(mask, dtype=bool)
        if effective_mask.shape != analysis.shape:
            raise ValueError("mask must have the same shape as the analyzed image")
    if kind == "TEM":
        return CenterRefinementResult(kind, default_center, "fft_origin", None)
    clipped = _winsorize(analysis, effective_mask)
    if seed_xy is not None:
        center = (float(seed_xy[0]), float(seed_xy[1]))
        center_source = "provided"
    else:
        center = _search_dp_center(
            clipped, default_center, mask=effective_mask, reciprocal_step_xy=steps, config=config
        )
        center_source = "radial_sharpness"
    center, refinement = _refine_dp_center(
        clipped, center, mask=effective_mask, reciprocal_step_xy=steps, config=config
    )
    return CenterRefinementResult(
        kind, (float(center[0]), float(center[1])), center_source, refinement
    )


def _families_to_phases(
    phases: StructureFamily | Structure | Sequence[StructureFamily | Structure],
) -> list[_Phase]:
    if isinstance(phases, (StructureFamily, Structure)):
        items: Sequence[StructureFamily | Structure] = [phases]
    else:
        items = phases

    normalized: list[_Phase] = []
    for index, item in enumerate(items):
        if isinstance(item, Structure):
            normalized.append(
                _Phase(
                    label=f"structure:{index}",
                    formula=item.composition.reduced_formula,
                    structure=item,
                    source=item,
                )
            )
            continue
        if not isinstance(item, StructureFamily):
            raise TypeError("phases must contain StructureFamily or pymatgen Structure objects")
        candidate = item.representative
        converted = OptimadeStructure(candidate.record.resource).as_pymatgen
        if not isinstance(converted, Structure):
            raise TypeError(f"{candidate.key} is not a periodic pymatgen Structure")
        normalized.append(
            _Phase(
                label=candidate.key,
                formula=candidate.record.formula,
                structure=converted,
                source=item,
            )
        )
    if not normalized:
        raise ValueError("at least one candidate phase is required")
    return normalized


_REFLECTION_CACHE: OrderedDict[tuple[str, float], tuple[PredictedReflection, ...]] = OrderedDict()
_REFLECTION_CACHE_SIZE = 128


def _structure_fingerprint(structure: Structure) -> str:
    """A key that changes whenever the lattice, the species or the positions change."""
    digest = hashlib.sha256()
    digest.update(np.round(structure.lattice.matrix, 10).tobytes())
    digest.update(np.round(structure.frac_coords, 10).tobytes())
    for site in structure:
        species = sorted((str(sp), round(float(occ), 10)) for sp, occ in site.species.items())
        digest.update(repr(species).encode())
    return digest.hexdigest()


def predict_reflections(structure: Structure, q_max: float) -> list[PredictedReflection]:
    """Predict allowed powder reflections of a structure up to ``q_max`` (Å⁻¹).

    XRD intensities provide an approximate powder-pattern prior, including multiplicity.
    They are not a dynamical electron-diffraction calculation. Results are sorted by q.
    Cached per structure and ``q_max`` (the pymatgen pattern costs ~0.7 s per phase, several
    seconds for large cells, and indexing asks for it at every call).
    """
    if not isinstance(structure, Structure):
        raise TypeError("structure must be a pymatgen Structure")
    if not np.isfinite(q_max) or q_max <= 0:
        raise ValueError("q_max must be finite and positive")
    key = (_structure_fingerprint(structure), round(float(q_max), 9))
    cached = _REFLECTION_CACHE.get(key)
    if cached is None:
        cached = tuple(_compute_reflections(structure, q_max))
        _REFLECTION_CACHE[key] = cached
        while len(_REFLECTION_CACHE) > _REFLECTION_CACHE_SIZE:
            _REFLECTION_CACHE.popitem(last=False)
    else:
        _REFLECTION_CACHE.move_to_end(key)
    return list(cached)


def _compute_reflections(structure: Structure, q_max: float) -> list[PredictedReflection]:
    reciprocal_points = structure.lattice.reciprocal_lattice_crystallographic.get_points_in_sphere(
        [[0, 0, 0]], [0, 0, 0], q_max
    )
    if not any(point[1] > 0 for point in reciprocal_points):
        return []
    wavelength = min(1.0, 1.0 / max(q_max, 1e-6))
    # Restrict computation to the requested q interval. A full 180-degree pattern
    # can hit the Lorentz-factor singularity and suppress all lower-angle lines
    # during Pymatgen's relative-intensity filtering, even with scaled=False.
    two_theta_max = float(np.degrees(2.0 * np.arcsin(wavelength * q_max / 2.0)))
    pattern = XRDCalculator(wavelength=wavelength).get_pattern(
        structure,
        scaled=False,
        two_theta_range=(0.0, two_theta_max),
    )
    predicted: list[PredictedReflection] = []
    for d, entries, intensity in zip(pattern.d_hkls, pattern.hkls, pattern.y, strict=True):
        q = 1.0 / float(d)
        if q > q_max + 1e-12:
            continue
        hkls = tuple(tuple(int(value) for value in entry["hkl"]) for entry in entries)
        predicted.append(PredictedReflection(q=q, hkls=hkls, intensity=float(intensity)))
    predicted.sort(key=lambda item: item.q)
    return predicted


# Backward-compatible aliases for the former private names.
_PredictedRing = PredictedReflection
_predicted_powder_rings = predict_reflections


def _q_tolerance(q: float, config: PowderIndexingConfig) -> float:
    return max(config.q_abs_tolerance, config.q_rel_tolerance * abs(q))


def _profile_similarity(
    observed: list[PowderRing],
    predicted: list[PredictedReflection],
    q_range: tuple[float, float],
    sigma: float,
    *,
    use_xrd_intensities: bool,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Compare broadened, nonnegative stick spectra over the same measured interval.

    Observed integrated strengths are approximated by prominence * FWHM. Both spectra
    use the same Gaussian width and independent normalization. Cosine similarity
    includes all predicted lines, so unmatched strong lines increase the denominator
    without increasing the overlap. No formula-specific preferences are applied.
    """
    lo, hi = q_range
    grid = np.linspace(lo, hi, max(64, int(np.ceil((hi - lo) / (sigma / 4))) + 1))
    obs = np.zeros_like(grid)
    pred = np.zeros_like(grid)
    observed_weights = np.array(
        [max(r.prominence * r.width_px, 0.0) for r in observed], dtype=float
    )
    if not np.any(observed_weights):
        observed_weights = np.ones(len(observed))
    predicted_weights = np.array(
        [max(r.intensity, 0.0) if use_xrd_intensities else 1.0 for r in predicted], dtype=float
    )
    if not np.any(predicted_weights):
        predicted_weights = np.ones(len(predicted))
    # Normalize before constructing profiles to avoid large structure-dependent scales.
    observed_weights /= observed_weights.max()
    predicted_weights /= predicted_weights.max()
    for ring, weight in zip(observed, observed_weights, strict=True):
        obs += weight * np.exp(-0.5 * ((grid - ring.q) / sigma) ** 2)
    for ring, weight in zip(predicted, predicted_weights, strict=True):
        # Limit work to the part where a Gaussian has non-negligible support.
        selected = np.abs(grid - ring.q) <= 6 * sigma
        pred[selected] += weight * np.exp(-0.5 * ((grid[selected] - ring.q) / sigma) ** 2)
    norm = float(np.linalg.norm(obs) * np.linalg.norm(pred))
    similarity = float(np.clip(np.dot(obs, pred) / norm, 0, 1)) if norm else 0.0
    return similarity, observed_weights, predicted_weights


def _match_phase(
    phase_index: int,
    phase: _Phase,
    observed: list[PowderRing],
    *,
    config: PowderIndexingConfig,
) -> PowderPhaseHypothesis | None:
    lo, hi = config.q_range or (
        min(float(r.q) - _q_tolerance(float(r.q), config) for r in observed),
        max(float(r.q) + _q_tolerance(float(r.q), config) for r in observed),
    )
    predicted = [r for r in predict_reflections(phase.structure, hi) if lo <= r.q <= hi]
    if not predicted:
        return None
    candidates: list[tuple[float, float, int, int]] = []
    for observed_index, ring in enumerate(observed):
        q = float(ring.q)
        tolerance = _q_tolerance(q, config)
        for predicted_index, theoretical in enumerate(predicted):
            error = abs(q - theoretical.q)
            if error <= tolerance:
                candidates.append((error / tolerance, error, observed_index, predicted_index))

    candidates.sort()
    used_observed: set[int] = set()
    used_predicted: set[int] = set()
    matches: list[PowderRingMatch] = []
    normalized_errors: list[float] = []
    absolute_errors: list[float] = []
    for normalized, error, observed_index, predicted_index in candidates:
        if observed_index in used_observed or predicted_index in used_predicted:
            continue
        used_observed.add(observed_index)
        used_predicted.add(predicted_index)
        theoretical = predicted[predicted_index]
        matches.append(
            PowderRingMatch(
                observed_ring_index=observed_index,
                observed_q=float(observed[observed_index].q),
                predicted_q=theoretical.q,
                hkls=theoretical.hkls,
                error=error,
            )
        )
        normalized_errors.append(normalized)
        absolute_errors.append(error)

    if len(matches) < config.min_support_rings:
        return None
    rms = float(np.sqrt(np.mean(np.square(absolute_errors))))
    normalized_rms = float(np.sqrt(np.mean(np.square(normalized_errors))))
    sigma = config.profile_sigma_q or config.q_abs_tolerance / 2
    similarity, obs_weights, pred_weights = _profile_similarity(
        observed,
        predicted,
        (lo, hi),
        sigma,
        use_xrd_intensities=config.use_xrd_intensities,
    )
    observed_coverage = float(sum(obs_weights[i] for i in used_observed) / obs_weights.sum())
    # Include unresolved/split predicted neighbours rather than only assigned sticks.
    explained_predicted = [
        any(abs(r.q - float(o.q)) <= _q_tolerance(float(o.q), config) for o in observed)
        for r in predicted
    ]
    predicted_coverage = float(pred_weights[explained_predicted].sum() / pred_weights.sum())
    intensity_f1 = (
        2 * observed_coverage * predicted_coverage / (observed_coverage + predicted_coverage)
        if observed_coverage + predicted_coverage
        else 0.0
    )
    score = float(similarity * intensity_f1 * np.exp(-0.5 * normalized_rms**2))
    matches.sort(key=lambda match: match.observed_ring_index)
    return PowderPhaseHypothesis(
        phase_index=phase_index,
        phase_label=phase.label,
        formula=phase.formula,
        matches=matches,
        rms_q_error=rms,
        normalized_rms_error=normalized_rms,
        matched_fraction=len(matches) / len(observed),
        score=score,
        intensity_similarity=similarity,
        predicted_intensity_coverage=predicted_coverage,
        observed_intensity_coverage=observed_coverage,
        intensity_f1=float(intensity_f1),
    )


def _select_phase_mixture(
    hypotheses: list[PowderPhaseHypothesis],
    ring_count: int,
    config: PowderIndexingConfig,
) -> tuple[list[PowderPhaseHypothesis], set[int]]:
    selected: list[PowderPhaseHypothesis] = []
    covered: set[int] = set()
    remaining = list(hypotheses)
    while remaining and len(selected) < config.max_solutions:
        ranked: list[tuple[float, int, float, PowderPhaseHypothesis]] = []
        for hypothesis in remaining:
            new_rings = hypothesis.matched_ring_indices - covered
            if len(new_rings) < config.min_new_rings:
                continue
            ranked.append(
                (
                    hypothesis.score * len(new_rings) / hypothesis.support_rings,
                    len(new_rings),
                    -hypothesis.normalized_rms_error,
                    hypothesis,
                )
            )
        if not ranked:
            break
        ranked.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        best = ranked[0][3]
        selected.append(best)
        covered.update(best.matched_ring_indices)
        remaining = [item for item in remaining if item is not best]
        if len(covered) == ring_count:
            break
    return selected, covered


def index_powder_pattern(
    rings: PowderRingDetectionResult,
    phases: StructureFamily | Structure | Sequence[StructureFamily | Structure],
    *,
    config: PowderIndexingConfig | None = None,
) -> PowderIndexingResult:
    """Match calibrated powder-ring positions against one or more candidate phases.

    Rank by spectrum cosine similarity, intensity-weighted F1, and positional agreement.
    Approximate measured peak areas are compared with XRD powder intensities by default.
    All predicted lines in the measured q interval contribute, including missing lines.
    These intensity priors are approximate for TEM. Mixture selection is exploratory.
    """

    config = config or PowderIndexingConfig()
    observed = rings.rings
    if not observed:
        return PowderIndexingResult(hypotheses=[], solutions=[], unassigned_ring_indices=())
    if any(ring.q is None for ring in observed):
        raise ValueError(
            "powder rings are not calibrated; provide pixel_size to detect_powder_rings"
        )

    if config.q_abs_tolerance <= 0 or config.q_rel_tolerance < 0:
        raise ValueError("q_abs_tolerance must be positive and q_rel_tolerance nonnegative")
    if config.profile_sigma_q is not None and config.profile_sigma_q <= 0:
        raise ValueError("profile_sigma_q must be positive")
    if config.q_range is not None:
        lo, hi = config.q_range
        if not np.isfinite([lo, hi]).all() or not 0 <= lo < hi:
            raise ValueError("q_range must contain finite increasing nonnegative bounds")
        if any(not lo <= float(r.q) <= hi for r in observed):
            raise ValueError("observed rings must lie within q_range")
    normalized_phases = _families_to_phases(phases)
    hypotheses: list[PowderPhaseHypothesis] = []
    for phase_index, phase in enumerate(normalized_phases):
        hypothesis = _match_phase(phase_index, phase, observed, config=config)
        if hypothesis is not None:
            hypotheses.append(hypothesis)

    hypotheses.sort(
        key=lambda hypothesis: (
            -hypothesis.score,
            -hypothesis.support_rings,
            hypothesis.normalized_rms_error,
            hypothesis.phase_index,
        )
    )
    solutions, covered = _select_phase_mixture(hypotheses, len(observed), config)
    unassigned = tuple(index for index in range(len(observed)) if index not in covered)
    return PowderIndexingResult(
        hypotheses=hypotheses,
        solutions=solutions,
        unassigned_ring_indices=unassigned,
    )
