from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from math import gcd
from typing import Any, Sequence

import numpy as np
from optimade.adapters.structures import Structure as OptimadeStructure
from pymatgen.core import Structure

from ..models import StructureFamily
from .reciprocal_peaks import PeakDetectionResult


@dataclass(slots=True, frozen=True)
class ZoneAxisIndexingConfig:
    """Configuration for geometric phase/zone-axis indexing.

    Defaults are deliberately conservative prototype values and must be validated on real
    microscope data before they are treated as scientific defaults.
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
    max_hypotheses: int = 300
    q_margin_fraction: float = 0.10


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

    @property
    def support_groups(self) -> int:
        return len(self.matches)

    @property
    def matched_group_indices(self) -> frozenset[int]:
        return frozenset(match.group_index for match in self.matches)

    @property
    def matched_peak_indices(self) -> tuple[int, ...]:
        return tuple(
            sorted({index for match in self.matches for index in match.peak_indices})
        )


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


def _reduce_axis(axis: np.ndarray) -> tuple[int, int, int]:
    values = [int(round(value)) for value in axis]
    common = 0
    for value in values:
        common = gcd(common, abs(value))
    if common:
        values = [value // common for value in values]
    result = _canonical_hkl(tuple(values))
    return result


def _line_angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    denominator = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denominator <= 0:
        return 0.0
    cosine = float(np.clip(abs(np.dot(v1, v2)) / denominator, 0.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _oriented_angle_deg(v1: np.ndarray, v2: np.ndarray) -> float:
    denominator = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    if denominator <= 0:
        return 0.0
    cosine = float(np.clip(np.dot(v1, v2) / denominator, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def _q_tolerance(q: float, config: ZoneAxisIndexingConfig) -> float:
    return max(config.q_abs_tolerance, config.q_rel_tolerance * abs(q))


def _q_matches(observed_q: float, theoretical_q: float, config: ZoneAxisIndexingConfig) -> bool:
    return abs(observed_q - theoretical_q) <= _q_tolerance(observed_q, config)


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
        for member_index in members:
            member = detected[member_index]
            vector, _ = _canonical_2d(
                np.array([float(member.qx), float(member.qy)], dtype=float)
            )
            vectors.append(vector)
            visited.add(member_index)

        qxy = np.mean(vectors, axis=0)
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
    for h, k, l in product(values, repeat=3):
        if h == 0 and k == 0 and l == 0:
            continue
        hkl = _canonical_hkl((h, k, l))
        if hkl in seen:
            continue
        seen.add(hkl)
        g = np.asarray(reciprocal.get_cartesian_coords(hkl), dtype=float)
        q = float(np.linalg.norm(g))
        if q <= q_max + 1e-12:
            reflections.append(_Reflection(hkl=hkl, g=g, q=q))

    reflections.sort(key=lambda reflection: reflection.q)
    return reflections


def _choose_second_sign(
    g1: np.ndarray,
    g2: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
) -> int:
    observed = _oriented_angle_deg(q1, q2)
    positive = abs(_oriented_angle_deg(g1, g2) - observed)
    negative = abs(_oriented_angle_deg(g1, -g2) - observed)
    return 1 if positive <= negative else -1


def _predict_zone_pattern(
    reflections: list[_Reflection],
    zone_axis: tuple[int, int, int],
    *,
    seed_g1: np.ndarray,
    seed_g2: np.ndarray,
    observed_q1: np.ndarray,
    observed_q2: np.ndarray,
) -> list[tuple[_Reflection, np.ndarray, tuple[int, int, int]]]:
    basis_3d = np.column_stack([seed_g1, seed_g2])
    basis_2d = np.column_stack([observed_q1, observed_q2])
    zone = np.asarray(zone_axis, dtype=int)
    predicted: list[tuple[_Reflection, np.ndarray, tuple[int, int, int]]] = []

    for reflection in reflections:
        if int(np.dot(np.asarray(reflection.hkl, dtype=int), zone)) != 0:
            continue
        coefficients, _, _, _ = np.linalg.lstsq(basis_3d, reflection.g, rcond=None)
        projected = basis_3d @ coefficients
        if np.linalg.norm(projected - reflection.g) > 1e-6 * max(1.0, reflection.q):
            continue
        qxy = basis_2d @ coefficients
        qxy, sign = _canonical_2d(qxy)
        hkl = tuple(int(sign * value) for value in reflection.hkl)
        predicted.append((reflection, qxy, hkl))
    return predicted


def _match_pattern(
    groups: list[_ObservedGroup],
    predicted: list[tuple[_Reflection, np.ndarray, tuple[int, int, int]]],
    *,
    config: ZoneAxisIndexingConfig,
) -> tuple[list[IndexedPeakMatch], float, float]:
    candidates: list[tuple[float, float, int, int]] = []
    for group_index, group in enumerate(groups):
        tolerance = _q_tolerance(group.q, config)
        for predicted_index, (_, qxy, _) in enumerate(predicted):
            distance = float(np.linalg.norm(group.qxy - qxy))
            if distance <= tolerance:
                candidates.append((distance / tolerance, distance, group_index, predicted_index))

    candidates.sort()
    used_groups: set[int] = set()
    used_predicted: set[int] = set()
    matches: list[IndexedPeakMatch] = []
    normalized_errors: list[float] = []
    absolute_errors: list[float] = []

    for normalized, distance, group_index, predicted_index in candidates:
        if group_index in used_groups or predicted_index in used_predicted:
            continue
        used_groups.add(group_index)
        used_predicted.add(predicted_index)
        group = groups[group_index]
        _, qxy, hkl = predicted[predicted_index]
        matches.append(
            IndexedPeakMatch(
                group_index=group.index,
                peak_indices=group.peak_indices,
                hkl=hkl,
                observed_qxy=(float(group.qxy[0]), float(group.qxy[1])),
                predicted_qxy=(float(qxy[0]), float(qxy[1])),
                error=distance,
            )
        )
        normalized_errors.append(normalized)
        absolute_errors.append(distance)

    rms = float(np.sqrt(np.mean(np.square(absolute_errors)))) if absolute_errors else np.inf
    normalized_rms = (
        float(np.sqrt(np.mean(np.square(normalized_errors)))) if normalized_errors else np.inf
    )
    matches.sort(key=lambda match: match.group_index)
    return matches, rms, normalized_rms


def _build_phase_hypotheses(
    phase_index: int,
    phase: _Phase,
    groups: list[_ObservedGroup],
    *,
    config: ZoneAxisIndexingConfig,
) -> list[ZoneAxisHypothesis]:
    if len(groups) < 2:
        return []

    q_max = max(group.q for group in groups) * (1.0 + config.q_margin_fraction)
    reflections = _enumerate_reflections(
        phase.structure,
        q_max=q_max,
        max_miller_index=config.max_miller_index,
    )
    if len(reflections) < 2:
        return []

    seed_groups = groups[: config.max_seed_groups]
    reflection_candidates: dict[int, list[_Reflection]] = {
        group.index: [
            reflection
            for reflection in reflections
            if _q_matches(group.q, reflection.q, config)
        ]
        for group in seed_groups
    }

    deduplicated: dict[
        tuple[int, tuple[int, int, int], frozenset[int]], ZoneAxisHypothesis
    ] = {}

    for first in range(len(seed_groups)):
        group1 = seed_groups[first]
        for second in range(first + 1, len(seed_groups)):
            group2 = seed_groups[second]
            observed_line_angle = _line_angle_deg(group1.qxy, group2.qxy)
            if observed_line_angle < config.min_seed_angle_deg:
                continue

            for reflection1 in reflection_candidates[group1.index]:
                for reflection2 in reflection_candidates[group2.index]:
                    axis_raw = np.cross(
                        np.asarray(reflection1.hkl, dtype=int),
                        np.asarray(reflection2.hkl, dtype=int),
                    )
                    if not np.any(axis_raw):
                        continue
                    theoretical_line_angle = _line_angle_deg(reflection1.g, reflection2.g)
                    if abs(theoretical_line_angle - observed_line_angle) > config.angle_tolerance_deg:
                        continue

                    zone_axis = _reduce_axis(axis_raw)
                    second_sign = _choose_second_sign(
                        reflection1.g,
                        reflection2.g,
                        group1.qxy,
                        group2.qxy,
                    )
                    seed_g1 = reflection1.g
                    seed_g2 = second_sign * reflection2.g
                    seed_hkl2 = tuple(second_sign * value for value in reflection2.hkl)

                    predicted = _predict_zone_pattern(
                        reflections,
                        zone_axis,
                        seed_g1=seed_g1,
                        seed_g2=seed_g2,
                        observed_q1=group1.qxy,
                        observed_q2=group2.qxy,
                    )
                    matches, rms, normalized_rms = _match_pattern(
                        groups,
                        predicted,
                        config=config,
                    )
                    if len(matches) < config.min_support_groups:
                        continue

                    matched_groups = frozenset(match.group_index for match in matches)
                    score = float(len(matches) * np.exp(-0.5 * normalized_rms**2))
                    hypothesis = ZoneAxisHypothesis(
                        phase_index=phase_index,
                        phase_label=phase.label,
                        formula=phase.formula,
                        zone_axis=zone_axis,
                        matches=matches,
                        seed_group_indices=(group1.index, group2.index),
                        seed_hkls=(reflection1.hkl, seed_hkl2),
                        rms_q_error=rms,
                        normalized_rms_error=normalized_rms,
                        matched_fraction=len(matches) / len(groups),
                        score=score,
                    )
                    key = (phase_index, zone_axis, matched_groups)
                    previous = deduplicated.get(key)
                    if previous is None or (
                        hypothesis.support_groups,
                        -hypothesis.normalized_rms_error,
                        hypothesis.score,
                    ) > (
                        previous.support_groups,
                        -previous.normalized_rms_error,
                        previous.score,
                    ):
                        deduplicated[key] = hypothesis

    hypotheses = list(deduplicated.values())
    hypotheses.sort(
        key=lambda hypothesis: (
            -hypothesis.support_groups,
            hypothesis.normalized_rms_error,
            -hypothesis.score,
            hypothesis.phase_index,
            hypothesis.zone_axis,
        )
    )
    return hypotheses[: config.max_hypotheses]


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

    The algorithm deliberately separates hypothesis generation from validation. Two
    non-collinear observed reciprocal vectors generate candidate ``(hkl1, hkl2, [uvw])``
    assignments for each supplied phase. Each candidate predicts the complete zero-order
    reciprocal lattice in detector coordinates and is scored against *all* observed peaks.

    Multiple hypotheses are then selected by incremental peak coverage, so the returned
    ``solutions`` may contain different phases, different orientations of the same phase,
    or both. ``hypotheses`` retains the wider ranked candidate set for ambiguity handling.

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
            -hypothesis.support_groups,
            hypothesis.normalized_rms_error,
            -hypothesis.score,
            hypothesis.phase_index,
            hypothesis.zone_axis,
        )
    )
    hypotheses = hypotheses[: config.max_hypotheses]
    solutions, covered_groups = _select_mixture(
        hypotheses,
        reflection_group_count=len(groups),
        config=config,
    )

    covered_peak_indices = {
        index
        for group in groups
        if group.index in covered_groups
        for index in group.peak_indices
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
