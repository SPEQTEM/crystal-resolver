"""Gatan .dm3/.dm4 loading, the cached radius map of ring detection and cached reflections."""

import sys
import types

import numpy as np
import pytest

from crystal_resolver.image_io import load_2d_image


def _fake_dm_reader(monkeypatch, signals):
    module = types.ModuleType("rsciio.digitalmicrograph")
    module.file_reader = lambda path: signals
    monkeypatch.setitem(sys.modules, "rsciio.digitalmicrograph", module)


def _axes(unit, scale, offset=0):
    return [
        {"name": "y", "units": unit, "scale": scale, "index_in_array": offset},
        {"name": "x", "units": unit, "scale": scale, "index_in_array": offset + 1},
    ]


def test_dm_image_is_loaded_with_its_calibration_and_a_repaired_micro_sign(monkeypatch, tmp_path):
    pytest.importorskip("pint")
    path = tmp_path / "image.dm4"
    path.write_bytes(b"")
    data = np.arange(20, dtype=float).reshape(4, 5)
    # some Gatan files store "µm" garbled: it must still give a calibration
    _fake_dm_reader(monkeypatch, [{"data": data, "axes": _axes("\ufffdm", 0.001), "metadata": {}}])
    loaded = load_2d_image(path)
    assert loaded.data.shape == (4, 5)
    assert [axis["units"] for axis in loaded.axes] == ["um", "um"]
    assert loaded.pixel_size_xy("TEM") == pytest.approx((10.0, 10.0))  # 1 nm = 10 Å


def test_dm_stack_needs_a_frame_index(monkeypatch, tmp_path):
    path = tmp_path / "stack.dm3"
    path.write_bytes(b"")
    stack = np.stack([np.zeros((4, 4)), np.ones((4, 4))])
    axes = [{"name": "t", "units": "s", "scale": 1.0, "index_in_array": 0}, *_axes("nm", 0.1, 1)]
    _fake_dm_reader(monkeypatch, [{"data": stack, "axes": axes, "metadata": {}}])
    with pytest.raises(ValueError, match="EMD_FRAME_INDEX"):
        load_2d_image(path)
    frame = load_2d_image(path, emd_frame_index=1)
    assert frame.data.shape == (4, 4) and frame.data.max() == 1.0
    assert [axis["index_in_array"] for axis in frame.axes] == [0, 1]


def test_radius_map_is_built_once_and_read_only():
    from crystal_resolver.tools.powder import _radius_map

    first, step = _radius_map((64, 80), (40.0, 32.0), None)
    again, _ = _radius_map((64, 80), np.array([40.0, 32.0]), None)
    assert again is first and step == 1.0
    assert not first.flags.writeable
    assert first[32, 40] == 0.0 and first[32, 43] == pytest.approx(3.0)
    other, _ = _radius_map((64, 80), (10.0, 32.0), None)
    assert other is not first and other[32, 10] == 0.0


def test_predicted_reflections_are_cached_per_structure():
    pytest.importorskip("pymatgen")
    from pymatgen.core import Lattice, Structure

    from crystal_resolver.tools.powder import predict_reflections

    nacl = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    first = predict_reflections(nacl, 1.0)
    first.clear()  # the caller's list is a copy: the cache is not affected
    second = predict_reflections(nacl, 1.0)
    assert second and second == predict_reflections(nacl.copy(), 1.0)
    larger = nacl.copy()
    larger.scale_lattice(larger.volume * 1.1)
    assert predict_reflections(larger, 1.0)[0].q < second[0].q  # another cell: computed again
