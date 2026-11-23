import numpy as np
import pytest

from crystal_resolver.tools import estimate_beam_stop_mask, mask_to_polygon, polygon_mask

SQUARE = [(100, 100), (200, 100), (200, 200), (100, 200)]


def test_polygon_mask_rasterizes_square():
    mask = polygon_mask(SQUARE, (256, 256))
    assert mask.shape == (256, 256)
    assert mask[150, 150]
    assert not mask[50, 50]
    assert 9000 < mask.sum() < 11000  # ~101x101 interior


def test_polygon_mask_margin_dilates():
    base = polygon_mask(SQUARE, (256, 256))
    dilated = polygon_mask(SQUARE, (256, 256), margin_px=5)
    assert dilated.sum() > base.sum()
    assert dilated[95, 150] and base[95, 150] == False


def test_polygon_mask_to_polygon_round_trip():
    mask = polygon_mask(SQUARE, (256, 256))
    vertices = mask_to_polygon(mask)
    assert vertices.ndim == 2 and vertices.shape[1] == 2
    assert 4 <= len(vertices) <= 8  # hull of a square
    rebuilt = polygon_mask(vertices, (256, 256))
    intersection = (mask & rebuilt).sum()
    union = (mask | rebuilt).sum()
    assert intersection / union > 0.95


def test_mask_to_polygon_disk():
    yy, xx = np.mgrid[:256, :256]
    disk = (xx - 128) ** 2 + (yy - 128) ** 2 <= 40**2
    vertices = mask_to_polygon(disk)
    assert len(vertices) >= 8
    rebuilt = polygon_mask(vertices, (256, 256))
    iou = (disk & rebuilt).sum() / (disk | rebuilt).sum()
    assert iou > 0.8


def test_mask_to_polygon_preserves_concavity():
    # L-shape: a convex hull would fill the notch; the traced outline must not.
    mask = np.zeros((128, 128), dtype=bool)
    mask[10:60, 10:60] = True
    mask[10:110, 60:110] = True
    vertices = mask_to_polygon(mask, tolerance_px=1.5)
    assert len(vertices) <= 12  # simplified, not one vertex per boundary pixel
    rebuilt = polygon_mask(vertices, (128, 128))
    iou = (mask & rebuilt).sum() / (mask | rebuilt).sum()
    assert iou > 0.9
    assert not rebuilt[100, 30]  # the notch (y >= 60, x < 60) stays empty


def test_mask_to_polygon_tolerance_controls_vertex_count():
    yy, xx = np.mgrid[:256, :256]
    disk = (xx - 128) ** 2 + (yy - 128) ** 2 <= 40**2
    coarse = mask_to_polygon(disk, tolerance_px=10.0)
    fine = mask_to_polygon(disk, tolerance_px=0.5)
    assert len(coarse) < len(fine)


def test_masks_validate_inputs():
    with pytest.raises(ValueError, match="at least three"):
        polygon_mask([(0, 0), (1, 1)], (64, 64))
    with pytest.raises(ValueError, match="shape"):
        polygon_mask(SQUARE, (0, 64))
    with pytest.raises(ValueError, match="margin"):
        polygon_mask(SQUARE, (64, 64), margin_px=-1)
    with pytest.raises(ValueError, match="nonempty"):
        mask_to_polygon(np.zeros((16, 16), dtype=bool))
    with pytest.raises(ValueError, match="tolerance"):
        mask_to_polygon(np.ones((4, 4), dtype=bool), tolerance_px=-1)


def _synthetic_frame():
    rng = np.random.default_rng(0)
    image = 100.0 + rng.normal(0, 5, (128, 128))
    image[40:80, 50:90] = 5.0  # beam-stop blob
    image[60, 70] = 500.0  # bright diffraction peak inside the stop shadow
    return image


def test_estimate_beam_stop_mask_finds_central_blob_and_fills_hole():
    image = _synthetic_frame()
    mask = estimate_beam_stop_mask(image, (70, 60), dark_threshold=60.0)
    assert mask.shape == image.shape and mask.dtype == bool
    assert mask[60, 70]  # hole from the bright peak is filled
    assert mask[50, 60] and not mask[10, 10]
    assert 1000 < mask.sum() < 2000  # ~40x40 blob


def test_estimate_beam_stop_mask_default_threshold_and_dilation():
    image = _synthetic_frame()
    base = estimate_beam_stop_mask(image, dark_threshold=60.0)
    default = estimate_beam_stop_mask(image)  # 0.5 * median = ~50 < 60
    assert (base == default).all()
    dilated = estimate_beam_stop_mask(image, dark_threshold=60.0, dilation_px=3)
    assert dilated.sum() > base.sum()
    assert dilated[37, 60] and not base[37, 60]


def test_estimate_beam_stop_mask_picks_component_nearest_center():
    image = np.full((128, 128), 100.0)
    image[10:20, 10:20] = 5.0  # small blob far from center
    image[60:100, 60:100] = 5.0  # big blob near center
    mask = estimate_beam_stop_mask(image, (80, 80), dark_threshold=60.0)
    assert mask[80, 80] and not mask[15, 15]
    # a noise-sized dark pixel at the center is ignored; nearest large blob wins
    image2 = np.full((128, 128), 100.0)
    image2[64, 64] = 5.0
    image2[60:100, 60:100] = 5.0
    image2[64, 64] = 100.0  # center pixel not dark; single-pixel noise elsewhere
    image2[64, 65] = 5.0
    mask2 = estimate_beam_stop_mask(image2, (64, 64), dark_threshold=60.0)
    assert mask2[80, 80] and mask2.sum() > 1000


def test_estimate_beam_stop_mask_validation():
    image = _synthetic_frame()
    with pytest.raises(ValueError, match="2D"):
        estimate_beam_stop_mask(np.zeros((4, 4, 4)))
    with pytest.raises(ValueError, match="dark_threshold"):
        estimate_beam_stop_mask(image, dark_threshold=np.inf)
    with pytest.raises(ValueError, match="min_component_fraction"):
        estimate_beam_stop_mask(image, min_component_fraction=0.0)
    with pytest.raises(ValueError, match="dilation_px"):
        estimate_beam_stop_mask(image, dilation_px=-1)
    with pytest.raises(ValueError, match="center_xy"):
        estimate_beam_stop_mask(image, center_xy=(np.nan, 0.0))
    empty = estimate_beam_stop_mask(np.full((32, 32), 100.0), dark_threshold=60.0)
    assert not empty.any()
