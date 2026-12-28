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
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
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


def test_friedel_pairs_with_shared_centroid_offset_do_not_cancel():
    structure = _simple_cubic(4.0)
    peaks = _peak_result([(0.25, 0.0), (0.0, 0.25), (0.25, 0.25), (0.5, 0.0)])
    for peak in peaks.peaks:
        # Both horizontal partners now have positive qy, crossing the old sign boundary.
        peak.qx += 0.0008
        peak.qy += 0.001
    result = index_zone_axes(peaks, structure, config=_tight_config())
    assert result.reflection_group_count == 4
    assert result.solutions[0].support_groups == 4
    assert not result.unassigned_peak_indices
    for match in result.solutions[0].matches:
        assert np.isclose(
            np.linalg.norm(match.observed_qxy), np.linalg.norm(match.predicted_qxy), atol=1e-10
        )
        assert np.isclose(
            match.error, np.linalg.norm(np.asarray(match.observed_qxy) - match.predicted_qxy)
        )


def test_indexes_nonorthogonal_lattice_in_oblique_zone():
    lattice = Lattice.from_parameters(4.1, 5.2, 6.3, 77.0, 84.0, 68.0)
    structure = Structure(lattice, ["Si"], [[0, 0, 0]])
    normal = lattice.get_cartesian_coords((1, 1, 1))
    normal /= np.linalg.norm(normal)
    first = np.array([1.0, 0.0, 0.0])
    first -= np.dot(first, normal) * normal
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    vectors = []
    for hkl in [(1, -1, 0), (0, 1, -1), (1, 0, -1), (2, -1, -1), (1, -2, 1)]:
        g = lattice.reciprocal_lattice_crystallographic.get_cartesian_coords(hkl)
        vectors.append(_rotate([np.dot(g, first), np.dot(g, second)], 31.0))
    result = index_zone_axes(_peak_result(vectors), structure, config=_tight_config())
    assert result.solutions[0].zone_axis == (1, 1, 1)
    assert result.solutions[0].support_groups == 5
    assert not result.unassigned_peak_indices


def test_gaussian_dp_has_full_coverage_without_stretching_the_lattice():
    from crystal_resolver.tools import detect_reciprocal_peaks

    # Notebook lattice, with a long c axis that made tilted zones competitive when
    # the old projection could compress their reciprocal vectors.
    a, b, c = 6.605849, 10.814440, 18.444050
    structure = Structure(Lattice.orthorhombic(a, b, c), ["Si"], [[0, 0, 0]])
    vectors = [np.array([h / a, k / b]) for h in range(-5, 6) for k in range(-5, 6) if h or k]
    vectors.sort(key=np.linalg.norm)
    size, sampling = 512, 0.005
    yy, xx = np.mgrid[:size, :size]
    center = (size - 1) / 2
    image = 350.0 * np.exp(-((xx - center) ** 2 + (yy - center) ** 2) / (2 * 2.2**2))
    for rank, vector in enumerate(vectors[:80]):
        x, y = center + vector / sampling
        image += (200.0 / (1 + 0.08 * rank)) * np.exp(
            -((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.4**2)
        )
    peaks = detect_reciprocal_peaks(image, "DP", pixel_size=sampling)
    result = index_zone_axes(peaks, structure)
    assert len(peaks.peaks) == 78
    assert result.reflection_group_count == 39
    assert result.solutions[0].zone_axis == (0, 0, 1)
    assert result.solutions[0].matched_fraction == 1.0
    assert not result.unassigned_peak_indices
    assert not any(
        h.zone_axis in ((1, 0, 1), (1, 0, -1)) and h.matched_fraction == 1.0
        for h in result.hypotheses
    )
    reciprocal = structure.lattice.reciprocal_lattice_crystallographic
    for hypothesis in result.hypotheses:
        for match in hypothesis.matches:
            expected_q = np.linalg.norm(reciprocal.get_cartesian_coords(match.hkl))
            assert np.isclose(np.linalg.norm(match.predicted_qxy), expected_q, atol=1e-10)
            assert np.isclose(
                match.error, np.linalg.norm(np.asarray(match.observed_qxy) - match.predicted_qxy)
            )


def test_assignment_preserves_coverage_when_nearest_matches_compete():
    from crystal_resolver.tools.zone_axis import _match_pattern, _observed_groups

    groups = _observed_groups(_peak_result([(0.25, 0.0), (0.25, 0.01)]))
    # Group 0 prefers reflection 0, but group 1 cannot reach reflection 1.
    # The two-group assignment must give group 0 its second choice.
    predicted = np.array([[0.25, 0.004], [0.25, -0.01]])
    hkls = np.array([[1, 0, 0], [1, 1, 0]])
    matches, _, _ = _match_pattern(
        groups,
        predicted,
        hkls,
        config=ZoneAxisIndexingConfig(q_abs_tolerance=0.015, q_rel_tolerance=0.0),
    )
    assert len(matches) == 2
    assert len({match.hkl for match in matches}) == 2
    assert all(match.error <= 0.015 for match in matches)


def test_orbit_representative_merges_symmetry_equivalents():
    from crystal_resolver.tools.zone_axis import _orbit_representative

    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    swap_hk = [[0, 1, 0], [1, 0, 0], [0, 0, 1]]
    flip_k = [[1, 0, 0], [0, -1, 0], [0, 0, 1]]
    ops = [identity, swap_hk, flip_k]
    family_011 = _orbit_representative((0, 1, 1), ops)
    # (0-11), (10-1) and Friedel mates belong to the same {011} family.
    assert _orbit_representative((0, -1, 1), ops) == family_011
    assert _orbit_representative((1, 0, -1), ops) == family_011
    assert _orbit_representative((0, -1, -1), ops) == family_011
    # A different family stays distinct.
    assert _orbit_representative((1, 1, 1), ops) != family_011
    assert _orbit_representative((2, 0, 0), ops) == _orbit_representative((0, 2, 0), ops)
