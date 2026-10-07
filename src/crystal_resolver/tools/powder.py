from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from optimade.adapters.structures import Structure as OptimadeStructure
from pymatgen.analysis.diffraction.xrd import XRDCalculator
from pymatgen.core import Structure
from scipy import ndimage, signal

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
    radial_bin_px: float = 1.0
    radial_smoothing_sigma: float = 1.0
    background_sigma_bins: float = 12.0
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


@dataclass(slots=True, frozen=True)
class PowderIndexingConfig:
    """Configuration for geometric powder phase matching."""

    q_abs_tolerance: float = 0.02
    q_rel_tolerance: float = 0.03
    q_margin_fraction: float = 0.10
    min_support_rings: int = 2
    min_new_rings: int = 1
    max_solutions: int = 6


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
class _PredictedRing:
    q: float
    hkls: tuple[tuple[int, int, int], ...]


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
        selected = (coordinate <= max_radius) & (counts > 0)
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
        work = ndimage.gaussian_filter(image, sigma=sigma)[::stride, ::stride]
        work_mask = mask[::stride, ::stride] if mask is not None else None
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
        config=config,
    )
    return float(center[0] * stride), float(center[1] * stride)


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

    yy, xx = np.mgrid[: image.shape[0], : image.shape[1]]
    theta = np.mod(np.arctan2(yy - center_xy[1], xx - center_xy[0]), 2.0 * np.pi)
    sector = np.floor(theta / (2.0 * np.pi) * config.angular_sectors).astype(int)
    threshold = baseline + 0.25 * prominence

    visible = 0
    active = 0
    for sector_index in range(config.angular_sectors):
        selected = annulus & (sector == sector_index)
        if np.count_nonzero(selected) < 2:
            continue
        visible += 1
        if float(np.median(image[selected])) > threshold:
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

    In DP mode, if ``center_xy`` is omitted, the diffraction center is estimated by finding
    the center that makes the azimuthally integrated radial profile maximally sharp.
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
        center_source = "radial_sharpness"

    coordinate, profile, _, effective_step = _radial_mean_profile(
        clipped,
        center,
        mask=effective_mask,
        reciprocal_step_xy=reciprocal_step_xy,
        radial_bin_px=config.radial_bin_px,
    )
    smooth = ndimage.gaussian_filter1d(profile, config.radial_smoothing_sigma)
    background = ndimage.gaussian_filter1d(smooth, config.background_sigma_bins)
    residual = smooth - background
    sigma = _robust_sigma(residual)
    min_prominence = config.prominence_sigma * max(sigma, np.finfo(float).eps)

    min_bin = int(np.ceil(config.min_radius_px / config.radial_bin_px))
    work = residual.copy()
    work[: min(min_bin, len(work))] = -np.inf
    peak_indices, properties = signal.find_peaks(
        work,
        prominence=min_prominence,
        distance=config.min_ring_distance_bins,
    )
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
            raise ValueError(f"{candidate.key} is not a periodic pymatgen Structure")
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


def _predicted_powder_rings(structure: Structure, q_max: float) -> list[_PredictedRing]:
    # XRDCalculator is used only as a convenient structure-factor/systematic-absence filter
    # and hkl-family generator. X-ray intensities themselves are deliberately ignored.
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
    predicted: list[_PredictedRing] = []
    for d, entries in zip(pattern.d_hkls, pattern.hkls, strict=True):
        q = 1.0 / float(d)
        if q > q_max + 1e-12:
            continue
        hkls = tuple(tuple(int(value) for value in entry["hkl"]) for entry in entries)
        predicted.append(_PredictedRing(q=q, hkls=hkls))
    predicted.sort(key=lambda item: item.q)
    return predicted


def _q_tolerance(q: float, config: PowderIndexingConfig) -> float:
    return max(config.q_abs_tolerance, config.q_rel_tolerance * abs(q))


def _match_phase(
    phase_index: int,
    phase: _Phase,
    observed: list[PowderRing],
    *,
    config: PowderIndexingConfig,
) -> PowderPhaseHypothesis | None:
    q_max = max(float(ring.q) for ring in observed) * (1.0 + config.q_margin_fraction)
    predicted = _predicted_powder_rings(phase.structure, q_max)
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
    score = float(len(matches) * np.exp(-0.5 * normalized_rms**2))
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
        ranked: list[tuple[int, float, float, PowderPhaseHypothesis]] = []
        for hypothesis in remaining:
            new_rings = hypothesis.matched_ring_indices - covered
            if len(new_rings) < config.min_new_rings:
                continue
            ranked.append(
                (
                    len(new_rings),
                    hypothesis.score,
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

    Ring positions are the primary evidence. XRD structure-factor calculations are used only
    to obtain allowed hkl families/systematic absences; X-ray intensities are ignored. The
    returned ``solutions`` may contain several phases when they explain complementary rings.
    """

    config = config or PowderIndexingConfig()
    observed = rings.rings
    if not observed:
        return PowderIndexingResult(hypotheses=[], solutions=[], unassigned_ring_indices=())
    if any(ring.q is None for ring in observed):
        raise ValueError(
            "powder rings are not calibrated; provide pixel_size to detect_powder_rings"
        )

    normalized_phases = _families_to_phases(phases)
    hypotheses: list[PowderPhaseHypothesis] = []
    for phase_index, phase in enumerate(normalized_phases):
        hypothesis = _match_phase(phase_index, phase, observed, config=config)
        if hypothesis is not None:
            hypotheses.append(hypothesis)

    hypotheses.sort(
        key=lambda hypothesis: (
            -hypothesis.support_rings,
            hypothesis.normalized_rms_error,
            -hypothesis.score,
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
