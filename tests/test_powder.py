import numpy as np
from pymatgen.core import Lattice, Structure

from crystal_resolver.tools import (
    PowderIndexingConfig,
    PowderRing,
    PowderRingDetectionConfig,
    PowderRingDetectionResult,
    detect_powder_rings,
    index_powder_pattern,
)


def _powder_image(shape, center, radii, amplitudes=None, sigma=1.0):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    rr = np.hypot(xx - center[0], yy - center[1])
    image = np.zeros(shape, dtype=float)
    if amplitudes is None:
        amplitudes = [100.0] * len(radii)
    for radius, amplitude in zip(radii, amplitudes, strict=True):
        image += amplitude * np.exp(-0.5 * ((rr - radius) / sigma) ** 2)
    image += 2.0 + 0.01 * rr
    return image


def _ring_result(q_values):
    rings = [
        PowderRing(
            radius_px=q / 0.01,
            q=q,
            d_angstrom=1.0 / q,
            intensity=100.0,
            prominence=50.0,
            width_px=2.0,
            angular_coverage=1.0,
        )
        for q in q_values
    ]
    return PowderRingDetectionResult(
        image_kind="DP",
        center_xy=(64.0, 64.0),
        center_source="provided",
        rings=rings,
        radial_coordinate_px=np.array([], dtype=float),
        radial_coordinate_q=np.array([], dtype=float),
        radial_profile=np.array([], dtype=float),
        radial_background=np.array([], dtype=float),
        radial_residual=np.array([], dtype=float),
        pixel_size_xy=(0.01, 0.01),
        reciprocal_step_xy=(0.01, 0.01),
    )


def _simple_cubic(a):
    return Structure(Lattice.cubic(a), ["Si"], [[0, 0, 0]])


def test_detects_rings_and_recovers_shifted_dp_center_with_mask():
    center = np.array([52.5, 43.0])
    image = _powder_image((96, 96), center, [14.0, 23.0, 32.0], sigma=0.9)

    # Simulate a beam-stop arm hiding a substantial angular sector.
    mask = np.zeros_like(image, dtype=bool)
    mask[40:48, :38] = True

    result = detect_powder_rings(
        image,
        "DP",
        pixel_size=0.01,
        mask=mask,
        config=PowderRingDetectionConfig(
            center_search_radius_px=9.0,
            center_coarse_step_px=2.0,
            center_fine_step_px=0.5,
            prominence_sigma=2.0,
            min_angular_coverage=0.45,
        ),
    )

    assert result.center_source == "radial_sharpness"
    assert np.linalg.norm(np.asarray(result.center_xy) - center) < 1.0
    assert result.radial_coordinate_q is not None
    assert len(result.rings) >= 3
    q_values = np.array([ring.q for ring in result.rings if ring.q is not None])
    for expected in (0.14, 0.23, 0.32):
        assert np.min(np.abs(q_values - expected)) < 0.012
    assert all(ring.angular_coverage >= 0.45 for ring in result.rings)


def test_sparse_spots_are_not_promoted_to_powder_ring():
    shape = (96, 96)
    center = np.array([48.0, 48.0])
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    image = np.zeros(shape, dtype=float)
    radius = 24.0
    for angle in np.radians([0, 90, 180, 270]):
        x = center[0] + radius * np.cos(angle)
        y = center[1] + radius * np.sin(angle)
        image += 100.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 1.2**2))

    result = detect_powder_rings(
        image,
        "DP",
        pixel_size=0.01,
        center_xy=tuple(center),
        config=PowderRingDetectionConfig(
            prominence_sigma=1.5,
            min_angular_coverage=0.35,
        ),
    )

    assert not result.rings


def test_indexes_single_powder_phase():
    phase = _simple_cubic(4.0)
    observed = _ring_result([0.25, np.sqrt(2) / 4.0, np.sqrt(3) / 4.0])
    result = index_powder_pattern(
        observed,
        phase,
        config=PowderIndexingConfig(
            q_abs_tolerance=0.004,
            q_rel_tolerance=0.005,
            min_support_rings=3,
        ),
    )

    assert result.solutions
    assert result.solutions[0].support_rings == 3
    assert not result.unassigned_ring_indices


def test_two_powder_phases_can_be_selected_from_one_pattern():
    phase_a = _simple_cubic(4.0)
    phase_b = _simple_cubic(5.0)
    observed = _ring_result(
        [
            1.0 / 4.0,
            np.sqrt(2) / 4.0,
            np.sqrt(3) / 4.0,
            1.0 / 5.0,
            np.sqrt(2) / 5.0,
            2.0 / 5.0,
        ]
    )
    result = index_powder_pattern(
        observed,
        [phase_a, phase_b],
        config=PowderIndexingConfig(
            q_abs_tolerance=0.004,
            q_rel_tolerance=0.005,
            min_support_rings=2,
            min_new_rings=1,
        ),
    )

    assert {solution.phase_index for solution in result.solutions} == {0, 1}
    assert not result.unassigned_ring_indices


def test_ring_positions_are_calibrated_at_bin_centers_with_subpixel_refinement():
    center = (48.0, 48.0)
    radii = [14.3, 23.7, 32.2]
    image = _powder_image((96, 96), center, radii, sigma=0.9)
    result = detect_powder_rings(
        image,
        "DP",
        pixel_size=0.01,
        center_xy=center,
        config=PowderRingDetectionConfig(prominence_sigma=2.0),
    )
    detected = np.array([ring.q for ring in result.rings])
    for radius in radii:
        assert np.min(np.abs(detected - radius * 0.01)) < 0.002


def test_candidate_with_no_reflections_in_observed_range_returns_no_solution():
    result = index_powder_pattern(_ring_result([0.03, 0.04]), _simple_cubic(4.0))
    assert not result.solutions
    assert result.unassigned_ring_indices == (0, 1)
