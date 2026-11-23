import numpy as np
import pytest

from crystal_resolver.tools import CenterRefinementResult, refine_center
from crystal_resolver.tools.powder import (
    PowderRingDetectionConfig,
    _normalize_pixel_size,
    _polish_center_sharpness,
    _prepare_image,
    _reciprocal_steps,
    _search_dp_center,
    _validate_image,
    _winsorize,
)

TRUE_CENTER = (130.4, 126.8)


def _ring_image(true_center=TRUE_CENTER, shape=(256, 256), noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    rr = np.hypot(xx - true_center[0], yy - true_center[1])
    image = np.full(shape, 2.0) + 0.01 * rr
    for radius, amp in zip((40.0, 70.0, 100.0), (100.0, 60.0, 30.0)):
        image += amp * np.exp(-0.5 * ((rr - radius) / 1.2) ** 2)
    if noise:
        image += noise * rng.standard_normal(shape)
    return image


def _error(center, true_center=TRUE_CENTER):
    return float(np.hypot(center[0] - true_center[0], center[1] - true_center[1]))


def test_refine_center_recovers_offset_center_subpixel():
    result = refine_center(_ring_image(), image_kind="DP")
    assert isinstance(result, CenterRefinementResult)
    assert result.center_source == "radial_sharpness"
    assert result.refinement is not None and result.refinement.status.startswith("accepted")
    assert _error(result.center_xy) < 0.1


def test_refine_center_with_beam_stop_mask():
    image = _ring_image()
    yy, xx = np.mgrid[: image.shape[0], : image.shape[1]]
    mask = np.hypot(xx - TRUE_CENTER[0], yy - TRUE_CENTER[1]) < 12
    result = refine_center(image, image_kind="DP", mask=mask)
    assert _error(result.center_xy) < 0.1


def test_refine_center_provided_seed_and_tem():
    image = _ring_image()
    seed = (129.0, 128.0)
    result = refine_center(image, seed, image_kind="DP")
    assert result.center_source == "provided"
    assert _error(result.center_xy) < 0.5
    n = 64
    tem = refine_center(np.zeros((n, n)), image_kind="TEM")
    assert tem.center_source == "fft_origin"
    assert tem.center_xy == (n // 2, n // 2)


def test_refine_center_validates_inputs():
    image = _ring_image()
    with pytest.raises(ValueError, match="image_kind"):
        refine_center(image, image_kind="nope")
    with pytest.raises(ValueError, match="same shape"):
        refine_center(image, mask=np.zeros((10, 10), bool))


def test_ring_refinement_matches_or_beats_sharpness_polish():
    """Benchmark guard: the exposed ring-agreement refinement must recover the true
    center at least as accurately as the alternative Nelder-Mead sharpness polish."""
    image = _ring_image(noise=1.0, seed=7)
    data = _validate_image(image)
    analysis, default_center, _ = _prepare_image(data, "DP")
    clipped = _winsorize(analysis, None)
    steps = _reciprocal_steps("DP", data.shape, _normalize_pixel_size(None))
    config = PowderRingDetectionConfig()
    coarse = _search_dp_center(
        clipped, default_center, mask=None, reciprocal_step_xy=steps, config=config
    )
    polished = _polish_center_sharpness(
        clipped, coarse, mask=None, reciprocal_step_xy=steps, config=config
    )
    public = refine_center(image, image_kind="DP")
    ring_err = _error(public.center_xy)
    polish_err = _error(polished)
    assert ring_err < 0.1
    assert polish_err < 0.5
    assert ring_err <= polish_err + 0.05
