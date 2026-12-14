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
from crystal_resolver.tools.powder import _refine_dp_center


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


def _different_ring_centers(centers, amplitudes, radii=(26, 50, 76)):
    return 2 + sum(
        _powder_image((192, 192), center, [radius], [amplitude]) - 2
        for center, radius, amplitude in zip(centers, radii, amplitudes, strict=True)
    )


def test_center_refinement_balances_three_rings_with_hundredfold_brightness_difference():
    true = (95.35, 96.2)
    image = _different_ring_centers([true] * 3, [20, 200, 2000])
    center, audit = _refine_dp_center(
        image,
        (97, 95),
        mask=None,
        reciprocal_step_xy=None,
        config=PowderRingDetectionConfig(),
    )
    assert audit.status == "accepted"
    assert len(audit.agreeing_ring_indices) == 3
    assert np.linalg.norm(np.asarray(center) - true) < 0.15
    assert min(audit.ring_sharpness_ratios) >= 0.99


def test_center_refinement_does_not_average_inconsistent_ring_centers():
    seed = (96, 96)
    image = _different_ring_centers([(92.8, 96), (99.2, 96), (96, 99.2)], [100] * 3)
    center, audit = _refine_dp_center(
        image,
        seed,
        mask=None,
        reciprocal_step_xy=None,
        config=PowderRingDetectionConfig(center_refine_radius_px=6, center_ring_agreement_px=1),
    )
    assert center == seed
    assert audit.status == "rings_disagree"
    assert not audit.agreeing_ring_indices
    assert audit.max_disagreement_px > 1


def test_two_consistent_rings_can_reject_a_brighter_ring_with_a_different_center():
    true = (95.35, 96.2)
    image = _different_ring_centers([true, true, (98.8, 94.4)], [20, 20, 2000])
    center, audit = _refine_dp_center(
        image,
        (96, 96),
        mask=None,
        reciprocal_step_xy=None,
        config=PowderRingDetectionConfig(center_refine_radius_px=5),
    )
    assert audit.status == "accepted_subset"
    assert len(audit.agreeing_ring_indices) == 2
    assert np.linalg.norm(np.asarray(center) - true) < 0.2


def test_one_ring_does_not_claim_independent_center_agreement():
    seed = (96, 96)
    image = _powder_image((192, 192), (95.35, 96.2), [50], sigma=1)
    center, audit = _refine_dp_center(
        image,
        seed,
        mask=None,
        reciprocal_step_xy=None,
        config=PowderRingDetectionConfig(),
    )
    assert center == seed
    assert audit.status == "insufficient_rings"


def test_native_pixel_refinement_improves_the_downsampled_center():
    true = np.array([386.17, 379.33])
    image = _powder_image((768, 768), true, [90, 180, 280], sigma=1)
    result = detect_powder_rings(image, "DP")
    audit = result.center_refinement
    assert audit.status == "accepted"
    refined_error = np.linalg.norm(np.asarray(result.center_xy) - true)
    assert refined_error < 0.15
    assert refined_error < np.linalg.norm(np.asarray(audit.seed_xy) - true) / 2


def test_center_search_excludes_the_central_feature_at_minimum_radius():
    true = np.array([95.5, 95.5])
    image = _powder_image((192, 192), true, [50, 65, 80], [10] * 3)
    yy, xx = np.indices(image.shape)
    image += 500 * np.exp(-((xx - 101.5) ** 2 + (yy - 92.5) ** 2) / (2 * 4**2))
    result = detect_powder_rings(
        image,
        "DP",
        config=PowderRingDetectionConfig(
            center_search_radius_px=10,
            min_radius_px=30,
            center_refine_rings=0,
        ),
    )
    assert np.linalg.norm(np.asarray(result.center_xy) - true) < 1


def test_masked_intensities_cannot_change_the_downsampled_or_refined_center():
    image = _powder_image((512, 512), (253.2, 258.4), [70, 130, 190])
    _, xx = np.indices(image.shape)
    mask = (xx >= 280) & (xx < 300)
    low, high = image.copy(), image.copy()
    low[mask], high[mask] = 0, 1e9
    a = detect_powder_rings(low, "DP", mask=mask)
    b = detect_powder_rings(high, "DP", mask=mask)
    np.testing.assert_allclose(a.center_xy, b.center_xy, atol=1e-10)
    assert a.center_refinement.seed_xy == b.center_refinement.seed_xy


def test_provided_center_bypasses_ring_refinement():
    image = _powder_image((96, 96), (48, 48), [20, 30])
    result = detect_powder_rings(image, "DP", center_xy=(47.1, 48.2))
    assert result.center_xy == (47.1, 48.2)
    assert result.center_refinement is None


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


def test_fractional_background_is_broad_without_changing_center_search():
    image = _powder_image((96, 96), (48.5, 46.0), [14, 23, 32])
    narrow = detect_powder_rings(image, "DP", pixel_size=0.01)
    broad = detect_powder_rings(
        image,
        "DP",
        pixel_size=0.01,
        config=PowderRingDetectionConfig(background_sigma_fraction=0.20),
    )
    assert broad.center_xy == narrow.center_xy
    # A wider baseline must contain less ring-scale curvature.
    assert np.linalg.norm(np.diff(broad.radial_background, n=2)) < np.linalg.norm(
        np.diff(narrow.radial_background, n=2)
    )


def test_intensity_score_penalizes_missing_strong_lines_and_dense_patterns(monkeypatch):
    from crystal_resolver.tools import powder

    correct = [powder.PredictedReflection(q, (), 1.0) for q in (0.25, 0.35, 0.45)]
    missing_strong = [*correct, powder.PredictedReflection(0.40, (), 50.0)]
    dense = [powder.PredictedReflection(float(q), (), 1.0) for q in np.arange(0.2, 0.5, 0.002)]
    patterns = {4: correct, 5: missing_strong, 6: dense}
    monkeypatch.setattr(
        powder, "predict_reflections", lambda s, q: patterns[round(s.lattice.a)]
    )
    result = index_powder_pattern(
        _ring_result([0.25, 0.35, 0.45]),
        [_simple_cubic(5), _simple_cubic(6), _simple_cubic(4)],
        config=PowderIndexingConfig(q_abs_tolerance=0.004, q_range=(0.2, 0.5)),
    )
    assert result.hypotheses[0].phase_index == 2
    assert result.solutions[0].phase_index == 2
    scores = {h.phase_index: h.score for h in result.hypotheses}
    assert scores[2] > 0.99
    assert scores[0] < 0.1
    assert scores[1] < 0.5


def test_intensity_score_distinguishes_equal_positions_and_is_scale_invariant(monkeypatch):
    from crystal_resolver.tools import powder

    q_values = [0.25, 0.35, 0.45]
    observed = _ring_result(q_values)
    for r, weight in zip(observed.rings, [1, 10, 1], strict=True):
        # Frozen ring dataclass: construct a replacement with the desired strength.
        from dataclasses import replace

        observed.rings[observed.rings.index(r)] = replace(r, prominence=weight)
    patterns = {
        4: [powder.PredictedReflection(q, (), w) for q, w in zip(q_values, [1, 10, 1], strict=True)],
        5: [powder.PredictedReflection(q, (), w) for q, w in zip(q_values, [10, 1, 10], strict=True)],
        6: [
            powder.PredictedReflection(q, (), w) for q, w in zip(q_values, [100, 1000, 100], strict=True)
        ],
    }
    monkeypatch.setattr(
        powder, "predict_reflections", lambda s, q: patterns[round(s.lattice.a)]
    )
    result = index_powder_pattern(
        observed,
        [_simple_cubic(a) for a in (4, 5, 6)],
        config=PowderIndexingConfig(q_abs_tolerance=0.004, q_range=(0.2, 0.5)),
    )
    scores = {h.phase_index: h.score for h in result.hypotheses}
    assert np.isclose(scores[0], scores[2])
    assert scores[0] > 0.99
    assert scores[1] < 0.3


def test_strong_missing_line_is_scored_across_full_explicit_measured_interval(monkeypatch):
    from crystal_resolver.tools import powder

    correct = [powder.PredictedReflection(q, (), 1.0) for q in (0.25, 0.35, 0.45)]
    monkeypatch.setattr(
        powder,
        "predict_reflections",
        lambda s, q: [
            *correct,
            powder.PredictedReflection(0.65, (), 20.0),
        ],
    )
    result = index_powder_pattern(
        _ring_result([0.25, 0.35, 0.45]),
        _simple_cubic(4),
        config=PowderIndexingConfig(q_abs_tolerance=0.004, q_range=(0.2, 0.7)),
    )
    assert result.hypotheses[0].score < 0.1
    assert np.isclose(result.hypotheses[0].predicted_intensity_coverage, 3 / 23)


def test_fwhm_background_scale_has_the_requested_isolated_gaussian_leakage():
    from crystal_resolver.tools.powder import _estimate_radial_background

    x = np.arange(501, dtype=float)
    peak_sigma = 4.0
    profile = 5.0 + 100.0 * np.exp(-0.5 * ((x - 250) / peak_sigma) ** 2)
    background, sigma, fwhm = _estimate_radial_background(
        profile, PowderRingDetectionConfig(background_max_peak_leakage=0.10)
    )
    assert np.isclose(fwhm, peak_sigma * np.sqrt(8 * np.log(2)), rtol=0.005)
    assert np.isclose(sigma / fwhm, np.sqrt(99) / np.sqrt(8 * np.log(2)))
    assert np.isclose((background[250] - 5.0) / 100.0, 0.10, rtol=0.01)


def test_fwhm_background_is_independent_of_calibration_and_keeps_center():
    image = _powder_image((96, 96), (48, 48), [14, 23, 32], sigma=0.9)
    config = PowderRingDetectionConfig(background_max_peak_leakage=0.10, prominence_sigma=2.0)
    a = detect_powder_rings(image, "DP", pixel_size=0.01, config=config)
    b = detect_powder_rings(image, "DP", pixel_size=0.02, config=config)
    default = detect_powder_rings(image, "DP", pixel_size=0.01)
    assert a.center_xy == default.center_xy == b.center_xy
    assert np.isclose(a.background_sigma_bins_used, b.background_sigma_bins_used)
    assert np.allclose(a.radial_background, b.radial_background)
    assert np.allclose(a.radial_coordinate_q * 2, b.radial_coordinate_q)
    assert a.background_peak_fwhm_bins is not None


def test_fwhm_background_reports_fixed_bin_fallback_without_peaks():
    from crystal_resolver.tools.powder import _estimate_radial_background

    background, sigma, fwhm = _estimate_radial_background(
        np.full(101, 5.0), PowderRingDetectionConfig(background_max_peak_leakage=0.10)
    )
    assert fwhm is None
    assert sigma == 12.0
    assert np.allclose(background, 5.0)


def test_snip_removes_peak_bias_and_preserves_weak_neighbours():
    from scipy.signal import find_peaks

    from crystal_resolver.tools.powder import _estimate_radial_background

    x = np.arange(501, dtype=float)
    continuum = 10 + 80 / (1 + x / 100) ** 2
    profile = continuum.copy()
    for center, amplitude, sigma in ((230, 3, 2), (250, 100, 4), (270, 3, 2)):
        profile += amplitude * np.exp(-0.5 * ((x - center) / sigma) ** 2)
    gaussian, _, _ = _estimate_radial_background(
        profile, PowderRingDetectionConfig(background_max_peak_leakage=0.10)
    )
    snip, half_window, fwhm = _estimate_radial_background(
        profile, PowderRingDetectionConfig(background_method="snip")
    )
    assert fwhm is not None and half_window >= 3 * fwhm
    # Peak-contaminated smoothing sits above the weak peaks; clipping removes that bias.
    assert gaussian[230] > profile[230]
    assert snip[230] < profile[230]
    peaks, _ = find_peaks(profile - snip, prominence=1)
    for expected in (230, 250, 270):
        assert np.min(np.abs(peaks - expected)) <= 1
    assert np.max(np.abs(snip[220:280] - continuum[220:280])) < 1.0


def test_snip_does_not_change_center_and_handles_masked_empty_annuli():
    image = _powder_image((96, 96), (48, 48), [14, 23, 32], sigma=0.9)
    yy, xx = np.mgrid[:96, :96]
    mask = np.hypot(xx - 48, yy - 48) < 10
    default = detect_powder_rings(image, "DP", pixel_size=0.01, mask=mask)
    snip = detect_powder_rings(
        image,
        "DP",
        pixel_size=0.01,
        mask=mask,
        config=PowderRingDetectionConfig(background_method="snip", prominence_sigma=1.5),
    )
    assert snip.center_xy == default.center_xy
    assert np.any(snip.radial_counts == 0)
    assert np.all(snip.radial_background[:8] > 1)
    assert snip.background_sigma_bins_used is None
    assert snip.background_half_window_bins_used > 0
