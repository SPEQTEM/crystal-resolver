import numpy as np
import pytest

from crystal_resolver.image_io import load_2d_image


def _write_emd(path, data, title="image", units="nm"):
    emd = pytest.importorskip("rsciio.emd")
    axes = [
        {
            "name": f"axis_{i}",
            "index_in_array": i,
            "size": size,
            "scale": 0.2 * (i + 1),
            "offset": 0.0,
            "units": units,
            "navigate": i < data.ndim - 2,
        }
        for i, size in enumerate(data.shape)
    ]
    emd.file_writer(
        str(path),
        {
            "data": data,
            "axes": axes,
            "metadata": {"General": {"title": title}, "Signal": {}},
            "original_metadata": {},
        },
    )


def test_emd_image_preserves_data_and_converts_calibration(tmp_path):
    path = tmp_path / "image.emd"
    expected = np.arange(12).reshape(3, 4)
    _write_emd(path, expected)
    loaded = load_2d_image(path)
    np.testing.assert_array_equal(loaded.data, expected)
    assert loaded.pixel_size_xy("TEM") == pytest.approx((4.0, 2.0))
    assert loaded.pixel_size_xy("DP") is None
    assert loaded.metadata["General"]["title"] == "image"


def test_emd_reciprocal_units_are_converted_to_inverse_angstrom(tmp_path):
    path = tmp_path / "dp.emd"
    _write_emd(path, np.arange(12).reshape(3, 4), units="1/nm")
    loaded = load_2d_image(path)
    assert loaded.pixel_size_xy("DP") == pytest.approx((0.04, 0.02))
    assert loaded.pixel_size_xy("TEM") is None


def test_emd_stack_requires_frame_selection(tmp_path):
    path = tmp_path / "stack.emd"
    expected = np.arange(24).reshape(2, 3, 4)
    _write_emd(path, expected)
    with pytest.raises(ValueError, match="EMD_FRAME_INDEX"):
        load_2d_image(path)
    loaded = load_2d_image(path, emd_frame_index=1)
    np.testing.assert_array_equal(loaded.data, expected[1])
    assert loaded.pixel_size_xy("TEM") == pytest.approx((6.0, 4.0))


def test_emd_multiple_images_require_dataset_selection(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "multiple.emd"
    second = tmp_path / "second.emd"
    _write_emd(path, np.zeros((3, 4)), title="first")
    _write_emd(second, np.ones((3, 4)), title="second")
    with h5py.File(path, "r+") as target, h5py.File(second, "r") as source:
        source.copy("signals/second", target["signals"], name="second")
    with pytest.raises(ValueError, match="EMD_SIGNAL_INDEX"):
        load_2d_image(path)
    selected = load_2d_image(path, emd_signal_index=1)
    np.testing.assert_array_equal(selected.data, np.ones((3, 4)))


def test_numpy_images_do_not_claim_metadata_calibration(tmp_path):
    path = tmp_path / "image.npy"
    np.save(path, np.arange(12).reshape(3, 4))
    loaded = load_2d_image(path)
    assert loaded.pixel_size_xy("DP") is None


def test_complex_fft_is_not_silently_cast_to_real(tmp_path):
    path = tmp_path / "fft.npy"
    np.save(path, np.ones((3, 4), dtype=complex))
    with pytest.raises(ValueError, match="Complex FFT"):
        load_2d_image(path)


def test_enriched_tiff_reads_reciprocal_units_and_header(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    from crystal_resolver.image_io import read_tiff_metadata

    xml = '''<Metadata xmlns="urn:fei:test">
    <Acquisition><AcquisitionDatetime>2026-06-23T14:39:20+02:00</AcquisitionDatetime></Acquisition>
    <BinaryResult><PixelSize><X unit="m¯¹" unitPrefixPower="-1">6940835.5</X>
    <Y unit="m¯¹" unitPrefixPower="-1">7000000</Y></PixelSize></BinaryResult>
    <Detectors><ImagingDetector><ExposureTime>1</ExposureTime></ImagingDetector></Detectors>
    </Metadata>'''
    path = tmp_path / "adorned.tiff"
    data = np.arange(20, dtype=np.uint16).reshape(4, 5)
    encoded = xml.encode("utf-8")
    tifffile.imwrite(path, data, extratags=[(34683, "B", len(encoded), encoded, False)])
    loaded = load_2d_image(path)
    np.testing.assert_array_equal(loaded.data, data)
    assert loaded.pixel_size_xy("DP") == pytest.approx((.00069408355, .0007))
    assert loaded.pixel_size_xy("TEM") is None
    axes, metadata = read_tiff_metadata(path)
    assert axes == loaded.axes
    assert metadata["acquisition_datetime"] == "2026-06-23T14:39:20+02:00"


def test_plain_tiff_does_not_guess_microscope_calibration(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    path = tmp_path / "plain.tiff"
    tifffile.imwrite(path, np.zeros((4, 5), dtype=np.uint16))
    assert load_2d_image(path).pixel_size_xy("DP") is None
