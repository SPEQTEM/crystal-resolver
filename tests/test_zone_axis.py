import numpy as np
from pymatgen.core import Lattice, Structure

from crystal_resolver.tools import (
    PeakDetectionResult,
    ReciprocalPeak,
    ZoneAxisIndexingConfig,
    index_zone_axes,
)


def _rotate(vector, angle_deg):
    angle = np.radians(angle_deg)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    return rotation @ np.asarray(vector, dtype=float)


def _peak_result(vectors, reciprocal_pixel_size=0.01):
    center = np.array([64.0, 64.0])
    peaks = []
    for pair_index, vector in enumerate(vectors):
        vector = np.asarray(vector, dtype=float)
        first = len(peaks)
        second = first + 1
        response = 100.0 - pair_index
        for qxy, partner in ((vector, second), (-vector, first)):
            xy = center + qxy / reciprocal_pixel_size
            peaks.append(
                ReciprocalPeak(
                    x=float(xy[0]),
                    y=float(xy[1]),
                    intensity=response,
                    response=response,
                    dx=float(xy[0] - center[0]),
                    dy=float(xy[1] - center[1]),
                    radius=float(np.linalg.norm(xy - center)),
                    angle_rad=float(np.arctan2(qxy[1], qxy[0])),
                    qx=float(qxy[0]),
                    qy=float(qxy[1]),
                    q=float(np.linalg.norm(qxy)),
                    friedel_status="matched",
                    friedel_partner=partner,
                )
            )
    return PeakDetectionResult(
        image_kind="DP",
        center_xy=(64.0, 64.0),
        center_source="provided",
        peaks=peaks,
        rejected_peaks=[],
        pixel_size_xy=(reciprocal_pixel_size, reciprocal_pixel_size),
        reciprocal_unit="1/angstrom",
    )


def _simple_cubic(a):
    return Structure(Lattice.cubic(a), ["Si"], [[0, 0, 0]])


def _tight_config():
    return ZoneAxisIndexingConfig(
        max_miller_index=4,
        q_abs_tolerance=0.006,
        q_rel_tolerance=0.01,
        angle_tolerance_deg=1.0,
        min_seed_angle_deg=8.0,
        min_support_groups=3,
        min_new_support_groups=2,
        max_solutions=5,
    )


def test_indexes_single_cubic_zone_axis():
    structure = _simple_cubic(4.0)
    peaks = _peak_result(
        [
            (0.25, 0.0),
            (0.0, 0.25),
            (0.25, 0.25),
            (0.50, 0.0),
        ]
    )

    result = index_zone_axes(peaks, structure, config=_tight_config())

    assert result.solutions
    assert result.solutions[0].support_groups >= 4
    assert sorted(abs(value) for value in result.solutions[0].zone_axis) == [0, 0, 1]
    assert not result.unassigned_peak_indices


def test_two_phases_can_be_selected_from_one_pattern():
    phase_a = _simple_cubic(4.0)
    phase_b = _simple_cubic(5.0)

    vectors_a = [
        np.array((0.25, 0.0)),
        np.array((0.0, 0.25)),
        np.array((0.25, 0.25)),
    ]
    vectors_b = [
        _rotate((0.20, 0.0), 23.0),
        _rotate((0.0, 0.20), 23.0),
        _rotate((0.20, 0.20), 23.0),
    ]
    peaks = _peak_result([*vectors_a, *vectors_b])

    result = index_zone_axes(peaks, [phase_a, phase_b], config=_tight_config())

    selected_phases = {solution.phase_index for solution in result.solutions}
    assert selected_phases == {0, 1}
    assert not result.unassigned_peak_indices


def test_two_orientations_of_same_phase_are_not_forced_into_one_solution():
    phase = _simple_cubic(4.0)
    first_orientation = [
        np.array((0.25, 0.0)),
        np.array((0.0, 0.25)),
        np.array((0.25, 0.25)),
    ]
    second_orientation = [
        _rotate((0.25, 0.0), 17.0),
        _rotate((0.0, 0.25), 17.0),
        _rotate((0.25, 0.25), 17.0),
    ]
    peaks = _peak_result([*first_orientation, *second_orientation])

    result = index_zone_axes(peaks, phase, config=_tight_config())

    assert len(result.solutions) >= 2
    assert all(solution.phase_index == 0 for solution in result.solutions)
    assert len({solution.matched_group_indices for solution in result.solutions}) >= 2
    assert not result.unassigned_peak_indices
