import numpy as np

from crystal_resolver.tools import detect_reciprocal_peaks


def _gaussian_spot(image, x, y, amplitude=100.0, sigma=1.2):
    yy, xx = np.mgrid[: image.shape[0], : image.shape[1]]
    image += amplitude * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))


def test_tem_image_is_fft_transformed_and_friedel_filtered():
    n = 96
    yy, xx = np.mgrid[:n, :n]
    image = np.cos(2 * np.pi * 7 * xx / n) + 0.8 * np.cos(2 * np.pi * 11 * yy / n)

    result = detect_reciprocal_peaks(
        image,
        "TEM",
        threshold_sigma=3.0,
        min_distance_px=3,
        friedel_tolerance_px=2.0,
    )

    assert result.center_source == "fft_origin"
    assert result.center_xy == (n // 2, n // 2)
    assert len(result.peaks) >= 4
    assert all(peak.friedel_status == "matched" for peak in result.peaks)


def test_tem_pixel_size_calibrates_fft_peaks():
    n = 96
    pixel_size_angstrom = 0.5
    yy, xx = np.mgrid[:n, :n]
    image = np.cos(2 * np.pi * 7 * xx / n) + 0.8 * np.cos(2 * np.pi * 11 * yy / n)

    result = detect_reciprocal_peaks(
        image,
        "TEM",
        pixel_size=pixel_size_angstrom,
        threshold_sigma=3.0,
        min_distance_px=3,
        friedel_tolerance_px=2.0,
    )

    expected = [7 / (n * pixel_size_angstrom), 11 / (n * pixel_size_angstrom)]
    measured = [peak.q for peak in result.peaks if peak.q is not None]
    assert result.reciprocal_unit == "1/angstrom"
    assert all(any(abs(q - target) < 0.01 for q in measured) for target in expected)


def test_dp_center_is_recovered_from_friedel_pairs():
    image = np.zeros((96, 96), dtype=float)
    center = np.array([51.0, 43.0])
    vectors = [(14, 3), (-5, 17), (11, -12)]
    for dx, dy in vectors:
        _gaussian_spot(image, *(center + (dx, dy)), amplitude=120)
        _gaussian_spot(image, *(center - (dx, dy)), amplitude=100)

    result = detect_reciprocal_peaks(
        image,
        "DP",
        infer_beam_stop=False,
        threshold_sigma=2.5,
        friedel_tolerance_px=2.5,
        center_exclusion_radius_px=3,
    )

    assert result.center_source == "friedel_symmetry"
    assert np.linalg.norm(np.asarray(result.center_xy) - center) < 1.0
    assert len(result.peaks) >= 6
    assert all(peak.friedel_status == "matched" for peak in result.peaks)


def test_dp_pixel_size_calibrates_peaks():
    image = np.zeros((96, 96), dtype=float)
    center = (48.0, 48.0)
    reciprocal_pixel_size = 0.02
    _gaussian_spot(image, 62, 51, amplitude=120)
    _gaussian_spot(image, 34, 45, amplitude=110)

    result = detect_reciprocal_peaks(
        image,
        "DP",
        pixel_size=reciprocal_pixel_size,
        center_xy=center,
        infer_beam_stop=False,
        threshold_sigma=2.5,
        friedel_tolerance_px=2.0,
    )

    expected_q = np.hypot(14, 3) * reciprocal_pixel_size
    assert result.pixel_size_xy == (reciprocal_pixel_size, reciprocal_pixel_size)
    assert result.reciprocal_unit == "1/angstrom"
    assert len(result.peaks) >= 2
    assert all(peak.q is not None for peak in result.peaks)
    assert any(abs(peak.q - expected_q) < 0.02 for peak in result.peaks)


def test_unpaired_spurious_dp_peak_is_rejected():
    image = np.zeros((96, 96), dtype=float)
    center = (48.0, 48.0)
    _gaussian_spot(image, 63, 52, amplitude=120)
    _gaussian_spot(image, 33, 44, amplitude=110)
    _gaussian_spot(image, 72, 70, amplitude=140)  # no Friedel partner

    result = detect_reciprocal_peaks(
        image,
        "DP",
        center_xy=center,
        infer_beam_stop=False,
        threshold_sigma=2.5,
        friedel_tolerance_px=2.0,
    )

    assert len(result.peaks) >= 2
    assert any(peak.friedel_status == "unpaired" for peak in result.rejected_peaks)


def test_peak_is_kept_when_friedel_partner_is_behind_beam_stop():
    image = np.zeros((96, 96), dtype=float)
    center = (48.0, 48.0)
    _gaussian_spot(image, 66, 52, amplitude=120)

    # Expected partner of (66, 52) around center (48, 48) is (30, 44).
    beam_stop = np.zeros_like(image, dtype=bool)
    beam_stop[40:49, 25:35] = True

    result = detect_reciprocal_peaks(
        image,
        "DP",
        center_xy=center,
        beam_stop_mask=beam_stop,
        threshold_sigma=2.5,
        friedel_tolerance_px=2.0,
    )

    assert len(result.peaks) == 1
    assert result.peaks[0].friedel_status == "occluded"


def test_explicit_mask_excludes_shadow_maxima_before_friedel_matching():
    image = np.full((64, 64), 10.0)
    _gaussian_spot(image, 20, 32)
    _gaussian_spot(image, 44, 32)
    mask = np.zeros_like(image, dtype=bool)
    mask[28:37, 40:49] = True
    result = detect_reciprocal_peaks(
        image,
        "DP",
        center_xy=(32, 32),
        beam_stop_mask=mask,
        threshold_sigma=3.0,
        min_distance_px=3,
    )
    assert len(result.peaks) == 1
    assert abs(result.peaks[0].x - 20) < 1
    assert result.peaks[0].friedel_status == "occluded"
    assert any(abs(p.x - 44) < 1 for p in result.rejected_peaks)
