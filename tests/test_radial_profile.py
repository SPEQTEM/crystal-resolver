import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from crystal_resolver.tools import (
    PredictedReflection,
    RadialProfile,
    predict_reflections,
    radial_profile,
)


def _ring_image(shape=(256, 256), center=(128.0, 128.0), radius=50.0, sigma=1.5):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    rr = np.hypot(xx - center[0], yy - center[1])
    return 2.0 + 100.0 * np.exp(-0.5 * ((rr - radius) / sigma) ** 2)


def test_radial_profile_peaks_at_ring_radius():
    result = radial_profile(_ring_image(), (128.0, 128.0), image_kind="DP")
    assert isinstance(result, RadialProfile)
    peak = int(np.argmax(result.profile))
    assert result.coordinate_px[peak] == pytest.approx(50.0, abs=1.5)
    assert result.coordinate_q is None


def test_radial_profile_calibrates_q():
    result = radial_profile(_ring_image(), (128.0, 128.0), image_kind="DP", pixel_size=0.01)
    assert result.coordinate_q is not None
    peak = int(np.argmax(result.profile))
    assert result.coordinate_q[peak] == pytest.approx(0.5, abs=0.02)


def test_radial_profile_mask_excludes_pixels():
    image = _ring_image()
    full = radial_profile(image, (128.0, 128.0))
    mask = np.zeros(image.shape, dtype=bool)
    mask[:, :100] = True  # intersects the ring (radius 50 around x=128)
    masked = radial_profile(image, (128.0, 128.0), mask=mask)
    peak = int(np.argmax(full.profile))
    assert masked.counts[peak] < full.counts[peak]


def test_radial_profile_tem_uses_exact_fft_origin():
    n = 256
    period_px = 16.0
    _, xx = np.mgrid[:n, :n]
    image = 10.0 + np.cos(2 * np.pi * xx / period_px)
    result = radial_profile(image, image_kind="TEM", pixel_size=1.0)
    assert result.center_xy == (n // 2, n // 2)
    assert result.coordinate_q is not None
    peak = int(np.argmax(result.profile))
    assert result.coordinate_q[peak] == pytest.approx(1 / period_px, rel=0.05)


def test_radial_profile_validates_inputs():
    image = _ring_image()
    with pytest.raises(ValueError, match="image_kind"):
        radial_profile(image, image_kind="nope")
    with pytest.raises(ValueError, match="same shape"):
        radial_profile(image, (128.0, 128.0), mask=np.zeros((10, 10), bool))
    with pytest.raises(ValueError, match="radial_bin_px"):
        radial_profile(image, (128.0, 128.0), radial_bin_px=0)


def test_predict_reflections_silicon():
    structure = Structure(Lattice.cubic(5.431), ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    reflections = predict_reflections(structure, q_max=1.0)
    assert reflections
    assert all(isinstance(reflection, PredictedReflection) for reflection in reflections)
    assert [reflection.q for reflection in reflections] == sorted(
        reflection.q for reflection in reflections
    )
    q111 = np.sqrt(3) / 5.431
    assert any(
        abs(reflection.q - q111) < 1e-9 and (1, 1, 1) in reflection.hkls
        for reflection in reflections
    )
    assert all(reflection.intensity >= 0 for reflection in reflections)


def test_predict_reflections_validates():
    structure = Structure(Lattice.cubic(4.0), ["Si"], [[0, 0, 0]])
    with pytest.raises(ValueError, match="q_max"):
        predict_reflections(structure, 0.0)
    with pytest.raises(TypeError, match="pymatgen Structure"):
        predict_reflections("not a structure", 1.0)
