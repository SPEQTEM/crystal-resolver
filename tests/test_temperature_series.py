from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from crystal_resolver.tools.temperature_series import discover_temperature_series, fit_local_peak


@pytest.mark.parametrize("fraction", ["1", "12", "123", "1234", "12345", "123456", "1234567"])
def test_header_timestamp_disambiguates_cooling_within_one_minute(tmp_path, fraction):
    tifffile = pytest.importorskip("tifffile")
    temperatures = [790, 800, 810, 800, 790]
    for index, temperature in enumerate(temperatures):
        minute = "1444" if index < 3 else "1445"
        stamp = datetime(2026, 6, 23, 14, 39, index * 7,
                         tzinfo=timezone(timedelta(hours=2))).isoformat()
        stamp = stamp.replace("+02:00", f".{fraction}+02:00")
        xml = f'''<Metadata><Acquisition><AcquisitionDatetime>{stamp}</AcquisitionDatetime>
        </Acquisition><BinaryResult><PixelSize><X unit="m^-1">6940835.5</X>
        <Y unit="m^-1">6940835.5</Y></PixelSize></BinaryResult>
        <Detectors><ImagingDetector><ExposureTime>1</ExposureTime></ImagingDetector></Detectors>
        </Metadata>'''
        encoded = xml.encode()
        tifffile.imwrite(tmp_path / f"image_{minute}_{temperature}.0.tiff",
                         np.zeros((4, 4), np.uint16),
                         extratags=[(34683, "B", len(encoded), encoded, False)])
    frames = discover_temperature_series(tmp_path)
    assert [f.temperature_c for f in frames] == temperatures
    assert [f.branch for f in frames] == ["heating"] * 3 + ["cooling"] * 2
    assert [f.ramp_segment for f in frames] == [0, 0, 0, 1, 1]
    assert frames[-1].elapsed_seconds == 28


def test_numbered_duplicate_frames_are_included_on_cooling_ramp(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    temperatures = [830, 835, 840, 845, 850, 845, 840]
    filenames = [
        "image_1610_830.0.tiff",
        "image_1610_835.0.tiff",
        "image_1610_840.0.tiff",
        "image_1610_845.0.tiff",
        "image_1610_850.0.tiff",
        "image_1610_845.0_0001.tiff",
        "image_1610_840.0_0001.tiff",
    ]
    for index, (temperature, filename) in enumerate(zip(temperatures, filenames)):
        stamp = datetime(2026, 10, 28, 16, 12, index * 7,
                         tzinfo=timezone(timedelta(hours=1))).isoformat()
        xml = f'''<Metadata><Acquisition><AcquisitionDatetime>{stamp}</AcquisitionDatetime>
        </Acquisition><BinaryResult><PixelSize><X unit="m^-1">6940835.5</X>
        <Y unit="m^-1">6940835.5</Y></PixelSize></BinaryResult>
        <Detectors><ImagingDetector><ExposureTime>1.5</ExposureTime></ImagingDetector></Detectors>
        </Metadata>'''
        encoded = xml.encode()
        tifffile.imwrite(
            tmp_path / filename,
            np.zeros((4, 4), np.uint16),
            extratags=[(34683, "B", len(encoded), encoded, False)],
        )

    frames = discover_temperature_series(tmp_path)

    assert [frame.temperature_c for frame in frames] == temperatures
    assert [frame.filename_sequence for frame in frames] == [0, 0, 0, 0, 0, 1, 1]
    assert [frame.branch for frame in frames] == ["heating"] * 5 + ["cooling"] * 2
    assert [frame.ramp_segment for frame in frames] == [0] * 5 + [1, 1]


def test_local_peak_area_and_width_are_independent_of_linear_background():
    q = np.linspace(.25, .31, 401)
    sigma = .002
    center = .2804
    height = 17
    signal = height * np.exp(-.5 * ((q - center) / sigma)**2)
    # Keep negative values in the local residual; do not force their baseline to zero.
    y = signal - 5 + 100 * (q - .28)
    fit = fit_local_peak(q, y, .28, .012, initial_fwhm_q=.006)
    assert fit.success and not fit.bound_limited
    assert fit.center_q == pytest.approx(center, abs=1e-8)
    assert fit.area == pytest.approx(height * sigma * np.sqrt(2 * np.pi), rel=1e-6)
    assert fit.fwhm_q == pytest.approx(sigma * 2.35482, rel=1e-6)


def test_missing_reciprocal_calibration_is_not_silently_guessed(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    tifffile.imwrite(tmp_path / "image_1444_455.0.tiff", np.zeros((4, 4), np.uint16))
    with pytest.raises(ValueError, match="missing acquisition timestamp or reciprocal calibration"):
        discover_temperature_series(tmp_path)


def test_transition_search_does_not_mistake_large_early_single_line_change_for_joint_loss():
    from crystal_resolver.tools.temperature_series import locate_ordering_transition

    temperature = np.arange(450., 851., 5.)
    ordered = 1 / (1 + np.exp((temperature - 770) / 5))
    # The unrelated early feature dominates a naive mean-gradient search.
    first = ordered + 12 * np.exp(-.5 * ((temperature - 500) / 8)**2)
    second = ordered.copy()
    result = locate_ordering_transition(temperature, np.column_stack([first, second]))
    assert result.joint_low_observed
    assert result.temperature_c == pytest.approx(770, abs=5)
    assert result.joint_low_onset_c >= 780


def test_transition_search_does_not_claim_joint_loss_when_one_line_remains():
    from crystal_resolver.tools.temperature_series import locate_ordering_transition

    temperature = np.arange(450., 851., 5.)
    ordered = 1 / (1 + np.exp((temperature - 770) / 5))
    result = locate_ordering_transition(temperature, np.column_stack([ordered, .5+.5*ordered]))
    assert not result.joint_low_observed
    assert result.joint_low_onset_c is None
