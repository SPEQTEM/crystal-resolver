from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
from optimade.adapters.structures import Structure as OptimadeStructure
from pymatgen.core import Structure
from scipy.optimize import linear_sum_assignment

from ..models import StructureFamily
from .reciprocal_peaks import PeakDetectionResult


@dataclass(slots=True, frozen=True)
class ZoneAxisIndexingConfig:
    """Configuration for geometric phase/zone-axis indexing.

    Defaults are deliberately conservative prototype values and must be validated on real
    microscope data before they are treated as scientific defaults.

    Seed pairs vote in orientation bins of ``orientation_merge_angle_deg``. At most
    ``max_orientation_candidates_per_phase`` distinct seed fits receive full-pattern
    assignment and rotation refinement. ``max_hypotheses_per_phase`` caps returned results.
    """

    max_miller_index: int = 8
    q_abs_tolerance: float = 0.02
    q_rel_tolerance: float = 0.03
    angle_tolerance_deg: float = 2.0
    min_seed_angle_deg: float = 8.0
    max_seed_groups: int = 24
    min_support_groups: int = 3
    min_new_support_groups: int = 2
    max_solutions: int = 6
    max_hypotheses_per_phase: int = 100
    max_orientation_candidates_per_phase: int = 256
    orientation_merge_angle_deg: float = 0.5
    q_margin_fraction: float = 0.10

    def __post_init__(self) -> None:
        if not 0 < self.orientation_merge_angle_deg < 90:
            raise ValueError("orientation_merge_angle_deg must be between 0 and 90")
        if self.max_orientation_candidates_per_phase < 1:
            raise ValueError("max_orientation_candidates_per_phase must be positive")
        if (
            not np.isfinite([self.q_abs_tolerance, self.q_rel_tolerance]).all()
            or min(self.q_abs_tolerance, self.q_rel_tolerance) < 0
            or self.q_abs_tolerance + self.q_rel_tolerance == 0
        ):
            raise ValueError("q tolerances must be finite, nonnegative, and not both zero")


@dataclass(slots=True, frozen=True)
class IndexedPeakMatch:
    """Assignment of one independent observed reciprocal vector to one reflection."""

    group_index: int
    peak_indices: tuple[int, ...]
    hkl: tuple[int, int, int]
    observed_qxy: tuple[float, float]
    predicted_qxy: tuple[float, float]
    error: float


@dataclass(slots=True)
class ZoneAxisHypothesis:
    """One phase/orientation hypothesis supported by a subset of observed peaks."""

    phase_index: int
    phase_label: str
    formula: str | None
    zone_axis: tuple[int, int, int]
    matches: list[IndexedPeakMatch]
    seed_group_indices: tuple[int, int]
    seed_hkls: tuple[tuple[int, int, int], tuple[int, int, int]]
    rms_q_error: float
    normalized_rms_error: float
    matched_fraction: float
    score: float
    hkl_families: frozenset[tuple[int, int, int]]

    @property
    def support_groups(self) -> int:
        return len(self.matches)

    @property
    def support_families(self) -> int:
        """Matched reflections deduplicated by crystal point-group symmetry.

        Symmetry-equivalent reflections such as (011) and (0-11) are one family:
        they are not independent evidence for the orientation.
        """
        return len(self.hkl_families)

    @property
    def matched_group_indices(self) -> frozenset[int]:
        return frozenset(match.group_index for match in self.matches)

    @property
    def matched_peak_indices(self) -> tuple[int, ...]:
        return tuple(sorted({index for match in self.matches for index in match.peak_indices}))


@dataclass(slots=True)
class ZoneAxisIndexingResult:
    """Ranked hypotheses plus a non-exclusive mixture interpretation."""

    hypotheses: list[ZoneAxisHypothesis]
    solutions: list[ZoneAxisHypothesis]
    unassigned_peak_indices: tuple[int, ...]
    reflection_group_count: int


@dataclass(slots=True, frozen=True)
class _Phase:
    label: str
    formula: str | None
    structure: Structure
    source: Any


@dataclass(slots=True)
class _ObservedGroup:
    index: int
    peak_indices: tuple[int, ...]
    qxy: np.ndarray
    q: float
    weight: float


@dataclass(slots=True, frozen=True)
class _Reflection:
    hkl: tuple[int, int, int]
    g: np.ndarray
    q: float


def _canonical_2d(vector: np.ndarray) -> tuple[np.ndarray, int]:
    """Map Friedel-equivalent vectors onto one detector-space half-plane."""

    x, y = float(vector[0]), float(vector[1])
    if y < -1e-12 or (abs(y) <= 1e-12 and x < 0):
        return -vector, -1
    return vector, 1


def _canonical_hkl(hkl: tuple[int, int, int]) -> tuple[int, int, int]:
    for value in hkl:
        if value > 0:
            return hkl
        if value < 0:
            return tuple(-component for component in hkl)
    return hkl


_IDENTITY_3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _point_group_rotations(structure: Structure) -> list[list[list[float]]]:
    """Fractional rotation matrices of the crystal point group (identity on failure)."""
    try:
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

        sga = SpacegroupAnalyzer(structure, symprec=0.05)
        ops = None
        for attr in ("get_symmetry_operations", "_get_symmetry", "get_symmetry"):
            if hasattr(sga, attr):
                ops = getattr(sga, attr)()
                break
        matrices = [np.asarray(r, dtype=float).tolist() for r in ops.rotation_matrices] if ops else []
        return matrices or [_IDENTITY_3]
    except Exception:
        return [_IDENTITY_3]


def _orbit_representative(
    hkl: tuple[int, int, int],
    rotation_matrices: list[list[list[float]]],
) -> tuple[int, int, int]:
    """Canonical hkl of its point-group orbit, with Friedel pairs identified.

    Reciprocal row vectors transform as ``hkl' = hkl @ R`` in fractional coords.
    """
    best = _canonical_hkl(hkl)
    for matrix in rotation_matrices:
        rotated = tuple(
            int(round(sum(hkl[i] * matrix[i][j] for i in range(3))))
            for j in range(3)
        )
        candidate = _canonical_hkl(rotated)
        if candidate < best:
            best = candidate
    return best


def _line_angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    denominator = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denominator <= 0:
        return 0.0
    cosine = float(np.clip(abs(np.dot(v1, v2)) / denominator, 0.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _q_tolerance(q: float, config: ZoneAxisIndexingConfig) -> float:
    return max(config.q_abs_tolerance, config.q_rel_tolerance * abs(q))


def _families_to_phases(
    phases: StructureFamily | Structure | Sequence[StructureFamily | Structure],
) -> list[_Phase]:
    if isinstance(phases, (StructureFamily, Structure)):
        phase_items: Sequence[StructureFamily | Structure] = [phases]
    else:
        phase_items = phases

    normalized: list[_Phase] = []
    for index, item in enumerate(phase_items):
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


def _observed_groups(peaks: PeakDetectionResult) -> list[_ObservedGroup]:
    detected = peaks.peaks
    if not detected:
        return []
    if any(peak.qx is None or peak.qy is None for peak in detected):
        raise ValueError(
            "peak coordinates are not calibrated; call detect_reciprocal_peaks(..., pixel_size=...)"
        )

    visited: set[int] = set()
    groups: list[_ObservedGroup] = []
    for index, peak in enumerate(detected):
        if index in visited:
            continue

        members = [index]
        partner = peak.friedel_partner
        if (
            partner is not None
            and 0 <= partner < len(detected)
            and partner != index
            and partner not in visited
        ):
            members.append(partner)

        vectors: list[np.ndarray] = []
        reference = np.array([float(peak.qx), float(peak.qy)], dtype=float)
        for member_index in members:
            member = detected[member_index]
            vector = np.array([float(member.qx), float(member.qy)], dtype=float)
            # Align partners relative to each other before choosing a half-plane.
            # Small shared centroid errors can put opposite vectors on the same side.
            vectors.append(vector if np.dot(vector, reference) >= 0 else -vector)
            visited.add(member_index)

        qxy, _ = _canonical_2d(np.mean(vectors, axis=0))
        q = float(np.linalg.norm(qxy))
        if q <= 0:
            continue
        weight = max(float(detected[i].response) for i in members)
        groups.append(
            _ObservedGroup(
                index=len(groups),
                peak_indices=tuple(members),
                qxy=qxy,
                q=q,
                weight=weight,
            )
        )

    groups.sort(key=lambda group: group.weight, reverse=True)
    for index, group in enumerate(groups):
        group.index = index
    return groups


def _enumerate_reflections(
    structure: Structure,
    *,
    q_max: float,
    max_miller_index: int,
) -> list[_Reflection]:
    reciprocal = structure.lattice.reciprocal_lattice_crystallographic
    seen: set[tuple[int, int, int]] = set()
    reflections: list[_Reflection] = []

    values = range(-max_miller_index, max_miller_index + 1)
    for h, k, ell in product(values, repeat=3):
        if h == 0 and k == 0 and ell == 0:
            continue
        hkl = _canonical_hkl((h, k, ell))
        if hkl in seen:
            continue
        seen.add(hkl)
        g = np.asarray(reciprocal.get_cartesian_coords(hkl), dtype=float)
        q = float(np.linalg.norm(g))
        if q <= q_max + 1e-12:
            reflections.append(_Reflection(hkl=hkl, g=g, q=q))

    reflections.sort(key=lambda reflection: reflection.q)
    return reflections


@dataclass(slots=True)
class _OrientationCandidate:
    zone_axis: tuple[int, int, int]
    projection: np.ndarray
    seed_group_indices: tuple[int, int]
    seed_hkls: tuple[tuple[int, int, int], tuple[int, int, int]]
    seed_error: float
    voters: set[tuple[int, int]]


def _orientation_candidates(
    groups: list[_ObservedGroup],
    reflections: list[_Reflection],
    *,
    config: ZoneAxisIndexingConfig,
) -> list[_OrientationCandidate]:
    """Batch length/angle screening, then vote for distinct rigid orientations.

    Projection rows are orthonormal: reciprocal distances and angles are preserved.
    The quantized orientation key is used only to consolidate seed votes; the retained
    projection is an actual seed fit, rather than a quantized or averaged transform.
    """
    vectors = np.array([reflection.g for reflection in reflections])
    lengths = np.array([reflection.q for reflection in reflections])
    hkls = np.array([reflection.hkl for reflection in reflections], dtype=int)
    seeds = groups[: config.max_seed_groups]
    radial_candidates = [
        np.flatnonzero(np.abs(lengths - group.q) <= _q_tolerance(group.q, config))
        for group in seeds
    ]
    bin_width = 2.0 * np.sin(np.radians(config.orientation_merge_angle_deg) / 2.0)
    votes: dict[tuple, _OrientationCandidate] = {}

    for first, group1 in enumerate(seeds):
        indices1 = radial_candidates[first]
        if not len(indices1):
            continue
        for second in range(first + 1, len(seeds)):
            group2 = seeds[second]
            indices2 = radial_candidates[second]
            observed_angle = _line_angle_deg(group1.qxy, group2.qxy)
            if not len(indices2) or observed_angle < config.min_seed_angle_deg:
                continue

            # The Cartesian products are small arrays after radial screening. No full
            # diffraction pattern is constructed while evaluating these seed pairs.
            i1 = np.repeat(indices1, len(indices2))
            i2 = np.tile(indices2, len(indices1))
            dot = np.einsum("ij,ij->i", vectors[i1], vectors[i2])
            cosines = np.clip(np.abs(dot) / (lengths[i1] * lengths[i2]), 0.0, 1.0)
            angles = np.degrees(np.arccos(cosines))
            keep = np.abs(angles - observed_angle) <= config.angle_tolerance_deg
            i1, i2, dot = i1[keep], i2[keep], dot[keep]
            if not len(i1):
                continue
            axes = np.cross(hkls[i1], hkls[i2])
            keep = np.any(axes != 0, axis=1)
            i1, i2, dot, axes = i1[keep], i2[keep], dot[keep], axes[keep]
            if not len(i1):
                continue

            # Choose the relative Friedel sign using the observed oriented angle.
            sign2 = np.where(dot * np.dot(group1.qxy, group2.qxy) < 0.0, -1, 1)
            e1 = vectors[i1] / lengths[i1, None]
            signed_g2 = vectors[i2] * sign2[:, None]
            x2 = np.einsum("ij,ij->i", e1, signed_g2)
            perpendicular = signed_g2 - x2[:, None] * e1
            y2 = np.linalg.norm(perpendicular, axis=1)
            handedness = 1 if np.linalg.det(np.column_stack([group1.qxy, group2.qxy])) >= 0 else -1
            e2 = perpendicular / y2[:, None] * handedness
            y2 *= handedness

            # Weighted 2-D orthogonal Procrustes has a closed-form rotation angle.
            # The plane basis itself is orthonormal; no scale or shear is fitted.
            w1 = 1.0 / _q_tolerance(group1.q, config) ** 2
            w2 = 1.0 / _q_tolerance(group2.q, config) ** 2
            a = w1 * lengths[i1] * group1.qxy[0] + w2 * (x2 * group2.qxy[0] + y2 * group2.qxy[1])
            b = w1 * lengths[i1] * group1.qxy[1] + w2 * (x2 * group2.qxy[1] - y2 * group2.qxy[0])
            theta = np.arctan2(b, a)
            cosine, sine = np.cos(theta), np.sin(theta)
            projection = np.stack(
                [
                    cosine[:, None] * e1 - sine[:, None] * e2,
                    sine[:, None] * e1 + cosine[:, None] * e2,
                ],
                axis=1,
            )
            prediction1 = np.einsum("nij,nj->ni", projection, vectors[i1])
            prediction2 = np.einsum("nij,nj->ni", projection, signed_g2)
            error1 = np.sum((prediction1 - group1.qxy) ** 2, axis=1) * w1
            error2 = np.sum((prediction2 - group2.qxy) ** 2, axis=1) * w2
            keep = (error1 <= 1.0) & (error2 <= 1.0)
            i1, i2, sign2, axes = i1[keep], i2[keep], sign2[keep], axes[keep]
            projection = projection[keep]
            errors = (error1 + error2)[keep]
            if not len(i1):
                continue

            axes //= np.gcd.reduce(np.abs(axes), axis=1)[:, None]
            first_nonzero = np.argmax(axes != 0, axis=1)
            axis_sign = np.sign(axes[np.arange(len(axes)), first_nonzero])
            axes *= axis_sign[:, None]
            # M and -M predict the same Friedel lines. Use one orientation key.
            flat = projection.reshape(-1, 6)
            significant = np.argmax(np.abs(flat), axis=1)
            orientation_sign = np.sign(flat[np.arange(len(flat)), significant])
            bins = np.rint(flat * orientation_sign[:, None] / bin_width).astype(int)
            seed_pair = (group1.index, group2.index)
            for row in range(len(i1)):
                zone_axis = tuple(int(value) for value in axes[row])
                key = (zone_axis, *bins[row])
                previous = votes.get(key)
                if previous is not None:
                    previous.voters.add(seed_pair)
                    if previous.seed_error <= errors[row]:
                        continue
                votes[key] = _OrientationCandidate(
                    zone_axis=zone_axis,
                    projection=projection[row],
                    seed_group_indices=seed_pair,
                    seed_hkls=(
                        reflections[i1[row]].hkl,
                        tuple(int(sign2[row] * value) for value in hkls[i2[row]]),
                    ),
                    seed_error=float(errors[row]),
                    voters=previous.voters if previous is not None else {seed_pair},
                )

    candidates = sorted(votes.values(), key=lambda item: (-len(item.voters), item.seed_error))
    return candidates[: config.max_orientation_candidates_per_phase]


def _match_pattern(
    groups: list[_ObservedGroup],
    predicted_qxy: np.ndarray,
    predicted_hkls: np.ndarray,
    *,
    config: ZoneAxisIndexingConfig,
) -> tuple[list[IndexedPeakMatch], float, float]:
    """Maximum-coverage, minimum-error one-to-one assignment of Friedel lines."""
    if not len(predicted_qxy):
        return [], np.inf, np.inf
    observed = np.array([group.qxy for group in groups])
    tolerance = np.array([_q_tolerance(group.q, config) for group in groups])
    positive = np.sum((observed[:, None, :] - predicted_qxy[None, :, :]) ** 2, axis=2)
    negative = np.sum((observed[:, None, :] + predicted_qxy[None, :, :]) ** 2, axis=2)
    squared_error = np.minimum(positive, negative)
    normalized_squared_error = squared_error / tolerance[:, None] ** 2
    valid = normalized_squared_error <= 1.0

    # Dummy columns allow unmatched groups. A single unmatched penalty exceeds
    # every possible sum of valid residuals, making coverage the first objective.
    unmatched_cost = len(groups) + 1.0
    cost = np.full((len(groups), len(predicted_qxy) + len(groups)), unmatched_cost)
    cost[:, : len(predicted_qxy)] = np.where(
        valid, normalized_squared_error, unmatched_cost * (len(groups) + 1.0)
    )
    rows, columns = linear_sum_assignment(cost)
    matches: list[IndexedPeakMatch] = []
    normalized_errors: list[float] = []
    absolute_errors: list[float] = []
    for row, column in zip(rows, columns, strict=True):
        if column >= len(predicted_qxy) or not valid[row, column]:
            continue
        sign = 1 if positive[row, column] <= negative[row, column] else -1
        group = groups[row]
        qxy = sign * predicted_qxy[column]
        error = float(np.sqrt(squared_error[row, column]))
        matches.append(
            IndexedPeakMatch(
                group_index=group.index,
                peak_indices=group.peak_indices,
                hkl=tuple(int(value) for value in sign * predicted_hkls[column]),
                observed_qxy=tuple(float(value) for value in group.qxy),
                predicted_qxy=tuple(float(value) for value in qxy),
                error=error,
            )
        )
        normalized_errors.append(float(normalized_squared_error[row, column]))
        absolute_errors.append(error**2)
    rms = float(np.sqrt(np.mean(absolute_errors))) if matches else np.inf
    normalized_rms = float(np.sqrt(np.mean(normalized_errors))) if matches else np.inf
    return matches, rms, normalized_rms


def _refine_rotation(
    projection: np.ndarray,
    matches: list[IndexedPeakMatch],
    *,
    config: ZoneAxisIndexingConfig,
) -> np.ndarray:
    """Refine only the in-plane rotation against all assigned groups."""
    observed = np.array([match.observed_qxy for match in matches])
    predicted = np.array([match.predicted_qxy for match in matches])
    weights = np.array(
        [1.0 / _q_tolerance(float(np.linalg.norm(vector)), config) ** 2 for vector in observed]
    )
    a = float(np.sum(weights[:, None] * predicted * observed))
    b = float(
        np.sum(weights * (predicted[:, 0] * observed[:, 1] - predicted[:, 1] * observed[:, 0]))
    )
    theta = np.arctan2(b, a)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return rotation @ projection


def _build_phase_hypotheses(
    phase_index: int,
    phase: _Phase,
    groups: list[_ObservedGroup],
    *,
    config: ZoneAxisIndexingConfig,
) -> list[ZoneAxisHypothesis]:
    if len(groups) < 2:
        return []
    q_max = max(
        max(group.q for group in groups) * (1.0 + config.q_margin_fraction),
        max(group.q + _q_tolerance(group.q, config) for group in groups),
    )
    reflections = _enumerate_reflections(
        phase.structure, q_max=q_max, max_miller_index=config.max_miller_index
    )
    if len(reflections) < 2:
        return []
    rotations = _point_group_rotations(phase.structure)
    family_of = {r.hkl: _orbit_representative(r.hkl, rotations) for r in reflections}
    orientations = _orientation_candidates(groups, reflections, config=config)
    vectors = np.array([reflection.g for reflection in reflections])
    hkls = np.array([reflection.hkl for reflection in reflections], dtype=int)
    zone_patterns: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
    deduplicated: dict[tuple, ZoneAxisHypothesis] = {}
    for orientation in orientations:
        axis = orientation.zone_axis
        if axis not in zone_patterns:
            in_zone = hkls @ np.asarray(axis) == 0
            zone_patterns[axis] = (vectors[in_zone], hkls[in_zone])
        zone_vectors, zone_hkls = zone_patterns[axis]
        projection = orientation.projection
        matches, rms, normalized_rms = _match_pattern(
            groups, zone_vectors @ projection.T, zone_hkls, config=config
        )
        if len(matches) < config.min_support_groups:
            continue
        refined = _refine_rotation(projection, matches, config=config)
        refined_matches, refined_rms, refined_normalized_rms = _match_pattern(
            groups, zone_vectors @ refined.T, zone_hkls, config=config
        )
        if (len(refined_matches), -refined_normalized_rms) > (len(matches), -normalized_rms):
            matches, rms, normalized_rms = refined_matches, refined_rms, refined_normalized_rms
        families = frozenset(family_of[_canonical_hkl(tuple(match.hkl))] for match in matches)
        hypothesis = ZoneAxisHypothesis(
            phase_index=phase_index,
            phase_label=phase.label,
            formula=phase.formula,
            zone_axis=axis,
            matches=matches,
            seed_group_indices=orientation.seed_group_indices,
            seed_hkls=orientation.seed_hkls,
            rms_q_error=rms,
            normalized_rms_error=normalized_rms,
            matched_fraction=len(matches) / len(groups),
            score=float(len(families) * np.exp(-0.5 * normalized_rms**2)),
            hkl_families=families,
        )
        key = (axis, hypothesis.matched_group_indices)
        previous = deduplicated.get(key)
        if previous is None or hypothesis.normalized_rms_error < previous.normalized_rms_error:
            deduplicated[key] = hypothesis
    hypotheses = sorted(
        deduplicated.values(),
        key=lambda hypothesis: (
            -hypothesis.support_families,
            hypothesis.normalized_rms_error,
            -hypothesis.score,
            hypothesis.phase_index,
            hypothesis.zone_axis,
        ),
    )
    return hypotheses[: config.max_hypotheses_per_phase]


def _select_mixture(
    hypotheses: list[ZoneAxisHypothesis],
    *,
    reflection_group_count: int,
    config: ZoneAxisIndexingConfig,
) -> tuple[list[ZoneAxisHypothesis], set[int]]:
    selected: list[ZoneAxisHypothesis] = []
    covered: set[int] = set()
    remaining = list(hypotheses)

    while remaining and len(selected) < config.max_solutions:
        ranked: list[tuple[int, float, float, ZoneAxisHypothesis]] = []
        for hypothesis in remaining:
            new_groups = hypothesis.matched_group_indices - covered
            if len(new_groups) < config.min_new_support_groups:
                continue
            ranked.append(
                (
                    len(new_groups),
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
        covered.update(best.matched_group_indices)

        # A hypothesis that explains exactly the same observed subset adds no information.
        remaining = [
            hypothesis
            for hypothesis in remaining
            if hypothesis is not best and not hypothesis.matched_group_indices <= covered
        ]
        if len(covered) == reflection_group_count:
            break

    return selected, covered


def index_zone_axes(
    peaks: PeakDetectionResult,
    phases: StructureFamily | Structure | Sequence[StructureFamily | Structure],
    *,
    config: ZoneAxisIndexingConfig | None = None,
) -> ZoneAxisIndexingResult:
    """Index one or more phases/orientations from calibrated reciprocal-space peaks.

    Two non-collinear observed reciprocal vectors generate candidate ``(hkl1, hkl2, [uvw])``
    assignments using batched length/angle screening. Distinct rigid orientations receive
    seed-pair votes; a bounded shortlist predicts the zero-order reciprocal lattice and is
    scored against all observed groups using one-to-one Friedel-invariant assignment.
    In-plane rotation is refined against the assigned groups. The calibrated reciprocal
    lengths and angles are preserved: scale and shear are never fitted.

    Multiple hypotheses are then selected by incremental peak coverage, so the returned
    ``solutions`` may contain different phases, different orientations of the same phase,
    or both. Each phase retains its own bounded hypothesis pool before mixture selection so
    a dominant phase cannot consume a shared candidate cap. ``hypotheses`` retains the wider
    ranked candidate set for ambiguity handling.

    This is a geometric indexer: diffraction/FFT intensities are used only indirectly for
    seed ordering through the peak detector response. They are not treated as kinematic or
    dynamical structure-factor evidence.
    """

    config = config or ZoneAxisIndexingConfig()
    groups = _observed_groups(peaks)
    if len(groups) < 2:
        return ZoneAxisIndexingResult(
            hypotheses=[],
            solutions=[],
            unassigned_peak_indices=tuple(range(len(peaks.peaks))),
            reflection_group_count=len(groups),
        )

    normalized_phases = _families_to_phases(phases)
    hypotheses: list[ZoneAxisHypothesis] = []
    for phase_index, phase in enumerate(normalized_phases):
        hypotheses.extend(
            _build_phase_hypotheses(
                phase_index,
                phase,
                groups,
                config=config,
            )
        )

    hypotheses.sort(
        key=lambda hypothesis: (
            -hypothesis.support_families,
            hypothesis.normalized_rms_error,
            -hypothesis.score,
            hypothesis.phase_index,
            hypothesis.zone_axis,
        )
    )
    solutions, covered_groups = _select_mixture(
        hypotheses,
        reflection_group_count=len(groups),
        config=config,
    )

    covered_peak_indices = {
        index for group in groups if group.index in covered_groups for index in group.peak_indices
    }
    unassigned = tuple(
        index for index in range(len(peaks.peaks)) if index not in covered_peak_indices
    )
    return ZoneAxisIndexingResult(
        hypotheses=hypotheses,
        solutions=solutions,
        unassigned_peak_indices=unassigned,
        reflection_group_count=len(groups),
    )
