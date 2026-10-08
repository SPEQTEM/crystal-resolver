from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import ndimage

ImageKind = Literal["TEM", "DP"]
FriedelStatus = Literal["matched", "occluded", "unpaired"]
PixelSize = float | tuple[float, float]


@dataclass(slots=True)
class ReciprocalPeak:
    """One detected reciprocal-space maximum.

    Pixel coordinates are always retained. When ``pixel_size`` is supplied to
    :func:`detect_reciprocal_peaks`, ``qx``, ``qy`` and ``q`` are populated in inverse
    angstrom (Å⁻¹).
    """

    x: float
    y: float
    intensity: float
    response: float
    dx: float
    dy: float
    radius: float
    angle_rad: float
    qx: float | None = None
    qy: float | None = None
    q: float | None = None
    friedel_status: FriedelStatus = "unpaired"
    friedel_partner: int | None = None


@dataclass(slots=True)
class PeakDetectionResult:
    """Output of :func:`detect_reciprocal_peaks`."""

    image_kind: ImageKind
    center_xy: tuple[float, float]
    center_source: str
    peaks: list[ReciprocalPeak]
    rejected_peaks: list[ReciprocalPeak]
    beam_stop_mask: np.ndarray | None = None
    pixel_size_xy: tuple[float, float] | None = None
    reciprocal_unit: str | None = None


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


def _normalize_pixel_size(pixel_size: PixelSize | None) -> tuple[float, float] | None:
    if pixel_size is None:
        return None
    if np.isscalar(pixel_size):
        sx = sy = float(pixel_size)
    else:
        if len(pixel_size) != 2:
            raise ValueError("pixel_size must be a scalar or an (x, y) pair")
        sx, sy = float(pixel_size[0]), float(pixel_size[1])
    if not np.isfinite(sx) or not np.isfinite(sy) or sx <= 0 or sy <= 0:
        raise ValueError("pixel_size values must be finite and positive")
    return sx, sy


def _prepare_analysis_image(
    image: np.ndarray,
    image_kind: ImageKind,
) -> tuple[np.ndarray, tuple[float, float], str]:
    if image_kind == "TEM":
        # Windowing suppresses FFT streaks caused by the finite image boundary.
        centered = image - np.mean(image)
        wy = np.hanning(image.shape[0])
        wx = np.hanning(image.shape[1])
        spectrum = np.abs(np.fft.fftshift(np.fft.fft2(centered * wy[:, None] * wx[None, :])))
        center = (float(image.shape[1] // 2), float(image.shape[0] // 2))
        return spectrum, center, "fft_origin"
    return image, ((image.shape[1] - 1) / 2.0, (image.shape[0] - 1) / 2.0), "image_center"


def _robust_sigma(values: np.ndarray) -> float:
    med = float(np.median(values))
    mad = float(np.median(np.abs(values - med)))
    return 1.4826 * mad if mad > 0 else float(np.std(values))


def _candidate_maxima(
    image: np.ndarray,
    *,
    background_sigma: float,
    peak_sigma: float,
    min_distance_px: int,
    threshold_sigma: float,
    border_px: int,
) -> tuple[np.ndarray, np.ndarray]:
    compressed = np.arcsinh(image - np.min(image))
    smooth = ndimage.gaussian_filter(compressed, peak_sigma)
    background = ndimage.gaussian_filter(compressed, background_sigma)
    response = smooth - background

    sigma = _robust_sigma(response)
    threshold = float(np.median(response)) + threshold_sigma * max(sigma, np.finfo(float).eps)
    size = 2 * min_distance_px + 1
    maxima = response == ndimage.maximum_filter(response, size=size, mode="nearest")
    maxima &= response > threshold

    if border_px > 0:
        maxima[:border_px, :] = False
        maxima[-border_px:, :] = False
        maxima[:, :border_px] = False
        maxima[:, -border_px:] = False

    return response, np.argwhere(maxima)


def _refine_centroid(
    response: np.ndarray,
    y: int,
    x: int,
    radius: int = 2,
) -> tuple[float, float, float]:
    y0 = max(0, y - radius)
    y1 = min(response.shape[0], y + radius + 1)
    x0 = max(0, x - radius)
    x1 = min(response.shape[1], x + radius + 1)
    patch = response[y0:y1, x0:x1]
    weights = np.clip(patch - np.min(patch), 0.0, None)
    total = float(weights.sum())
    if total <= 0:
        return float(x), float(y), float(response[y, x])
    yy, xx = np.mgrid[y0:y1, x0:x1]
    xr = float((weights * xx).sum() / total)
    yr = float((weights * yy).sum() / total)
    return xr, yr, float(response[y, x])


def _build_peaks(
    image: np.ndarray,
    response: np.ndarray,
    maxima: np.ndarray,
) -> list[ReciprocalPeak]:
    peaks: list[ReciprocalPeak] = []
    for y, x in maxima:
        xr, yr, peak_response = _refine_centroid(response, int(y), int(x))
        xi = int(np.clip(round(xr), 0, image.shape[1] - 1))
        yi = int(np.clip(round(yr), 0, image.shape[0] - 1))
        peaks.append(
            ReciprocalPeak(
                x=xr,
                y=yr,
                intensity=float(image[yi, xi]),
                response=peak_response,
                dx=0.0,
                dy=0.0,
                radius=0.0,
                angle_rad=0.0,
            )
        )
    peaks.sort(key=lambda p: p.response, reverse=True)
    return peaks


def _symmetry_score(
    center: np.ndarray,
    points: np.ndarray,
    tolerance: float,
) -> tuple[float, list[tuple[int, int]]]:
    reflected = 2.0 * center[None, :] - points
    distances = np.linalg.norm(reflected[:, None, :] - points[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    partners = np.argmin(distances, axis=1)
    best = distances[np.arange(len(points)), partners]
    matched = best <= tolerance
    score = float(np.sum(np.exp(-np.square(best[matched] / max(tolerance, 1e-9)))))

    pairs: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for i, ok in enumerate(matched):
        if not ok:
            continue
        j = int(partners[i])
        pair = (min(i, j), max(i, j))
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)
    return score, pairs


def _estimate_dp_center(
    peaks: list[ReciprocalPeak],
    shape: tuple[int, int],
    *,
    friedel_tolerance_px: float,
) -> tuple[tuple[float, float], str]:
    geometric = np.array([(shape[1] - 1) / 2.0, (shape[0] - 1) / 2.0], dtype=float)
    if len(peaks) < 2:
        return (float(geometric[0]), float(geometric[1])), "image_center"

    points = np.array([[p.x, p.y] for p in peaks], dtype=float)
    search_radius = 0.18 * min(shape)
    candidates: list[np.ndarray] = [geometric]

    # A visible direct beam is a useful candidate, but symmetry decides whether to trust it.
    central = np.linalg.norm(points - geometric[None, :], axis=1) <= search_radius
    if np.any(central):
        central_indices = np.where(central)[0]
        best_direct = max(central_indices, key=lambda i: peaks[int(i)].response)
        candidates.append(points[int(best_direct)])

    # Every true Friedel pair has the beam center as its midpoint. Midpoints close to the
    # detector center therefore provide a compact set of center hypotheses.
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            midpoint = 0.5 * (points[i] + points[j])
            if np.linalg.norm(midpoint - geometric) <= search_radius:
                candidates.append(midpoint)

    # Keep the search bounded for unusually dense peak lists.
    if len(candidates) > 400:
        stride = max(1, len(candidates) // 399)
        candidates = candidates[:1] + candidates[1::stride][:399]

    best_pairs: list[tuple[int, int]] = []
    best_key = (-np.inf, -np.inf)
    for candidate in candidates:
        score, pairs = _symmetry_score(candidate, points, friedel_tolerance_px)
        # Prefer a similarly good solution close to the detector center.
        key = (score, -float(np.linalg.norm(candidate - geometric)))
        if key > best_key:
            best_key = key
            best_pairs = pairs

    if best_pairs:
        midpoints = np.array([0.5 * (points[i] + points[j]) for i, j in best_pairs])
        refined = np.median(midpoints, axis=0)
        return (float(refined[0]), float(refined[1])), "friedel_symmetry"

    # If symmetry is unavailable, fall back to the strongest central maximum before the
    # geometric image center.
    if len(candidates) >= 2:
        direct = candidates[1]
        return (float(direct[0]), float(direct[1])), "direct_beam"
    return (float(geometric[0]), float(geometric[1])), "image_center"


def _infer_beam_stop_mask(
    image: np.ndarray,
    center_xy: tuple[float, float],
) -> np.ndarray:
    """Conservatively infer a central beam-stop shadow in a diffraction pattern.

    Only pixels that are anomalously dark relative to other pixels at the same radius and
    belong to a connected dark feature intersecting the beam center are marked. The mask is
    deliberately conservative; callers may provide an explicit mask when the stop geometry
    is known.
    """

    h, w = image.shape
    yy, xx = np.mgrid[:h, :w]
    cx, cy = center_xy
    radius = np.hypot(xx - cx, yy - cy)
    rbin = np.floor(radius).astype(int)
    max_r = int(min(h, w) * 0.45)

    dark = np.zeros_like(image, dtype=bool)
    for r in range(max_r + 1):
        ring = rbin == r
        values = image[ring]
        if values.size < 8:
            continue
        med = float(np.median(values))
        sigma = _robust_sigma(values)
        if sigma <= 0:
            continue
        dark[ring] = image[ring] < med - 3.0 * sigma

    dark = ndimage.binary_opening(dark, iterations=1)
    dark = ndimage.binary_dilation(dark, iterations=2)
    labels, nlabels = ndimage.label(dark)
    if nlabels == 0:
        return np.zeros_like(dark)

    central_radius = max(3.0, 0.025 * min(h, w))
    central = radius <= central_radius
    keep = np.zeros_like(dark)
    for label_id in range(1, nlabels + 1):
        component = labels == label_id
        if np.any(component & central):
            keep |= component
    return keep


def _masked(mask: np.ndarray | None, x: float, y: float) -> bool:
    if mask is None:
        return False
    xi = round(x)
    yi = round(y)
    if yi < 0 or yi >= mask.shape[0] or xi < 0 or xi >= mask.shape[1]:
        return True
    return bool(mask[yi, xi])


def _apply_friedel_filter(
    peaks: list[ReciprocalPeak],
    *,
    center_xy: tuple[float, float],
    tolerance_px: float,
    observable_mask: np.ndarray | None,
    center_exclusion_radius_px: float,
) -> tuple[list[ReciprocalPeak], list[ReciprocalPeak]]:
    cx, cy = center_xy
    masked = [p for p in peaks if _masked(observable_mask, p.x, p.y)]
    usable = [
        p
        for p in peaks
        if not _masked(observable_mask, p.x, p.y)
        and np.hypot(p.x - cx, p.y - cy) >= center_exclusion_radius_px
    ]
    if not usable:
        return [], masked

    points = np.array([[p.x, p.y] for p in usable], dtype=float)
    kept: list[ReciprocalPeak] = []
    rejected: list[ReciprocalPeak] = masked

    for i, peak in enumerate(usable):
        expected = np.array([2.0 * cx - peak.x, 2.0 * cy - peak.y])
        distances = np.linalg.norm(points - expected[None, :], axis=1)
        distances[i] = np.inf
        partner = int(np.argmin(distances)) if len(distances) > 1 else -1

        if partner >= 0 and distances[partner] <= tolerance_px:
            peak.friedel_status = "matched"
            peak.friedel_partner = None
            kept.append(peak)
        elif _masked(observable_mask, float(expected[0]), float(expected[1])):
            peak.friedel_status = "occluded"
            peak.friedel_partner = None
            kept.append(peak)
        else:
            peak.friedel_status = "unpaired"
            peak.friedel_partner = None
            rejected.append(peak)

    return kept, rejected


def _update_relative_coordinates(
    peaks: list[ReciprocalPeak],
    center_xy: tuple[float, float],
) -> None:
    cx, cy = center_xy
    for peak in peaks:
        peak.dx = peak.x - cx
        peak.dy = peak.y - cy
        peak.radius = float(np.hypot(peak.dx, peak.dy))
        peak.angle_rad = float(np.arctan2(peak.dy, peak.dx))


def _apply_reciprocal_calibration(
    peaks: list[ReciprocalPeak],
    *,
    image_kind: ImageKind,
    image_shape: tuple[int, int],
    pixel_size_xy: tuple[float, float] | None,
) -> None:
    if pixel_size_xy is None:
        return

    sx, sy = pixel_size_xy
    h, w = image_shape
    for peak in peaks:
        if image_kind == "TEM":
            # sx/sy are real-space sampling in Å/pixel. One FFT pixel therefore spans
            # 1/(N * sampling) in reciprocal space.
            peak.qx = peak.dx / (w * sx)
            peak.qy = peak.dy / (h * sy)
        else:
            # For DP, sx/sy are already reciprocal-space sampling in Å⁻¹/pixel.
            peak.qx = peak.dx * sx
            peak.qy = peak.dy * sy
        peak.q = float(np.hypot(peak.qx, peak.qy))


def _assign_partner_indices(
    peaks: list[ReciprocalPeak],
    *,
    center_xy: tuple[float, float],
    tolerance_px: float,
) -> None:
    """Assign partner indices after final sorting so indices remain valid to callers."""

    if len(peaks) < 2:
        return
    cx, cy = center_xy
    points = np.array([[p.x, p.y] for p in peaks], dtype=float)
    for i, peak in enumerate(peaks):
        if peak.friedel_status != "matched":
            peak.friedel_partner = None
            continue
        expected = np.array([2.0 * cx - peak.x, 2.0 * cy - peak.y])
        distances = np.linalg.norm(points - expected[None, :], axis=1)
        distances[i] = np.inf
        partner = int(np.argmin(distances))
        peak.friedel_partner = partner if distances[partner] <= tolerance_px else None


def detect_reciprocal_peaks(
    image: np.ndarray,
    image_kind: str,
    *,
    pixel_size: PixelSize | None = None,
    center_xy: tuple[float, float] | None = None,
    beam_stop_mask: np.ndarray | None = None,
    infer_beam_stop: bool = True,
    background_sigma: float = 12.0,
    peak_sigma: float = 1.0,
    min_distance_px: int = 4,
    threshold_sigma: float = 5.0,
    friedel_tolerance_px: float = 3.0,
    center_exclusion_radius_px: float = 4.0,
    border_px: int = 2,
) -> PeakDetectionResult:
    """Find reciprocal-space maxima in a TEM image or diffraction pattern.

    Parameters
    ----------
    image
        2D image array. For ``TEM`` the FFT magnitude is calculated internally. For ``DP``
        the input is interpreted directly as a diffraction pattern.
    image_kind
        ``"TEM"`` or ``"DP"`` (case-insensitive).
    pixel_size
        Optional scalar or ``(x, y)`` sampling used to calibrate the returned peaks. In
        ``TEM`` mode it is the real-space image sampling in Å/pixel. In ``DP`` mode it is
        the reciprocal-space sampling in Å⁻¹/pixel. When supplied, every returned peak has
        ``qx``, ``qy`` and ``q`` populated in Å⁻¹.
    center_xy
        Optional known diffraction center in pixel coordinates. For TEM FFTs the Fourier
        origin is exact and this argument is ignored.
    beam_stop_mask
        Optional boolean mask for inaccessible DP pixels. A reflection is retained when its
        Friedel partner should fall inside this mask. This avoids rejecting valid spots whose
        opposite reflection is hidden by the beam stop.
    infer_beam_stop
        In DP mode, conservatively infer a central beam-stop shadow when an explicit mask is
        not supplied.

    Notes
    -----
    Friedel validation is intentionally tri-state: ``matched``, ``occluded`` or ``unpaired``.
    Only the last state is rejected. Pixel coordinates are always retained even when
    reciprocal calibration is supplied.
    """

    data = _validate_image(image)
    kind = image_kind.upper()
    if kind not in {"TEM", "DP"}:
        raise ValueError("image_kind must be 'TEM' or 'DP'")
    typed_kind: ImageKind = kind  # type: ignore[assignment]
    pixel_size_xy = _normalize_pixel_size(pixel_size)

    analysis, default_center, center_source = _prepare_analysis_image(data, typed_kind)
    response, maxima = _candidate_maxima(
        analysis,
        background_sigma=background_sigma,
        peak_sigma=peak_sigma,
        min_distance_px=min_distance_px,
        threshold_sigma=threshold_sigma,
        border_px=border_px,
    )
    peaks = _build_peaks(analysis, response, maxima)

    if typed_kind == "TEM":
        center = default_center
    elif center_xy is not None:
        center = (float(center_xy[0]), float(center_xy[1]))
        center_source = "provided"
    else:
        center, center_source = _estimate_dp_center(
            peaks,
            analysis.shape,
            friedel_tolerance_px=friedel_tolerance_px,
        )

    effective_mask: np.ndarray | None = None
    if typed_kind == "DP":
        if beam_stop_mask is not None:
            effective_mask = np.asarray(beam_stop_mask, dtype=bool)
            if effective_mask.shape != analysis.shape:
                raise ValueError("beam_stop_mask must have the same shape as image")
        elif infer_beam_stop:
            effective_mask = _infer_beam_stop_mask(analysis, center)

    kept, rejected = _apply_friedel_filter(
        peaks,
        center_xy=center,
        tolerance_px=friedel_tolerance_px,
        observable_mask=effective_mask,
        center_exclusion_radius_px=center_exclusion_radius_px,
    )
    _update_relative_coordinates(kept, center)
    _update_relative_coordinates(rejected, center)
    _apply_reciprocal_calibration(
        kept,
        image_kind=typed_kind,
        image_shape=analysis.shape,
        pixel_size_xy=pixel_size_xy,
    )
    _apply_reciprocal_calibration(
        rejected,
        image_kind=typed_kind,
        image_shape=analysis.shape,
        pixel_size_xy=pixel_size_xy,
    )

    kept.sort(key=lambda p: p.response, reverse=True)
    rejected.sort(key=lambda p: p.response, reverse=True)
    _assign_partner_indices(kept, center_xy=center, tolerance_px=friedel_tolerance_px)

    return PeakDetectionResult(
        image_kind=typed_kind,
        center_xy=center,
        center_source=center_source,
        peaks=kept,
        rejected_peaks=rejected,
        beam_stop_mask=effective_mask,
        pixel_size_xy=pixel_size_xy,
        reciprocal_unit="1/angstrom" if pixel_size_xy is not None else None,
    )
