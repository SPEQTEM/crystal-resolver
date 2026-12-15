"""Optional microscopy-image loading for the debug notebooks."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _unit_registry():
    from pint import UnitRegistry

    return UnitRegistry()


def read_tiff_metadata(path: str | Path) -> tuple[tuple[dict, ...], dict]:
    """Read Thermo Fisher's enriched TIFF XML without loading image pixels.

    The explicit PixelSize unit is authoritative. ``unitPrefixPower`` is retained
    in the XML, but is not applied as another numeric multiplier: these exports
    already express reciprocal-metre values in the PixelSize text.
    Ordinary TIFFs have no microscopy calibration assigned by this reader.
    """
    try:
        import tifffile
    except ImportError as exc:
        raise RuntimeError("TIFF loading requires pip install -e '.[notebook]'") from exc
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        tag = page.tags.get(34683)  # FEI_TITAN / AutoScript TEM enriched header
        if tag is None:
            return (), {}
        xml = tag.value
        if isinstance(xml, bytes):
            xml = xml.decode("utf-8").rstrip("\x00")
        root = ET.fromstring(xml)
        # Handle both default-namespaced and unqualified Thermo Fisher exports.
        for element in root.iter():
            element.tag = element.tag.rsplit("}", 1)[-1]
        fields = {}

        def collect(element, prefix=""):
            key = f"{prefix}/{element.tag}" if prefix else element.tag
            if len(element) == 0 and element.text:
                fields[key] = element.text.strip()
            for child in element:
                collect(child, key)

        collect(root)
        properties = {
            item.attrib["name"]: item.attrib.get("value")
            for item in root.iter("CustomProperty") if "name" in item.attrib
        }
        metadata = {
            "ThermoFisher": fields,
            "CustomProperties": properties,
            "acquisition_datetime": root.findtext("Acquisition/AcquisitionDatetime"),
            "exposure_seconds": root.findtext("Detectors/ImagingDetector/ExposureTime"),
            "original_xml": xml,
        }
        axes = []
        for name, index in (("Y", 0), ("X", 1)):
            element = root.find(f"BinaryResult/PixelSize/{name}")
            if element is None or not element.text or not element.attrib.get("unit"):
                return (), metadata
            unit = element.attrib["unit"]
            unit = unit.replace("¯¹", "^-1").replace("⁻¹", "^-1").replace("µ", "u")
            scale = float(element.text)
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("TIFF PixelSize must be finite and positive")
            axes.append({"name": name.lower(), "index_in_array": index,
                         "scale": scale, "units": unit})
        return tuple(axes), metadata


@dataclass(slots=True)
class LoadedImage:
    data: np.ndarray
    axes: tuple[dict, ...] = ()
    metadata: dict = field(default_factory=dict)

    def pixel_size_xy(self, image_kind: str) -> tuple[float, float] | None:
        """Convert stored spatial-axis scales to the detector API's (x, y) units."""
        if image_kind.upper() not in {"DP", "TEM"}:
            raise ValueError("image_kind must be 'DP' or 'TEM'")
        if len(self.axes) != 2:
            return None
        from pint import DimensionalityError, UndefinedUnitError

        registry = _unit_registry()
        target = "1 / angstrom" if image_kind.upper() == "DP" else "angstrom"
        by_index = {axis["index_in_array"]: axis for axis in self.axes}
        steps = []
        for index in (1, 0):
            axis = by_index.get(index, {})
            if not axis.get("units") or "scale" not in axis:
                return None
            try:
                value = abs(
                    float(registry.Quantity(axis["scale"], axis["units"]).to(target).magnitude)
                )
            except (DimensionalityError, UndefinedUnitError, ValueError, TypeError):
                return None
            if not np.isfinite(value) or value <= 0:
                return None
            steps.append(value)
        return tuple(steps)


def _repair_unit(unit: object) -> object:
    """Repair a micro sign garbled by some Gatan files (e.g. ``'\ufffdm'`` for ``'µm'``)."""
    if isinstance(unit, str) and len(unit) == 2 and unit[1] == "m" and not unit[0].isascii():
        return "um"
    return unit


def load_2d_image(
    path: str | Path,
    *,
    emd_signal_index: int | None = None,
    emd_frame_index: int | tuple[int, ...] | None = None,
) -> LoadedImage:
    """Read an image, requiring explicit dataset/frame selection for ambiguous EMD files.

    EMD image data are loaded lazily until dataset/frame selection is complete. Axes and
    metadata are retained, but calibration is never applied implicitly by this function.
    RosettaSciIO and imageio are optional notebook dependencies.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    axes: tuple[dict, ...] = ()
    metadata: dict = {}
    if suffix == ".emd":
        try:
            from rsciio.emd import file_reader
            from rsciio.utils.file import get_file_handle
        except ImportError as exc:
            raise RuntimeError("EMD loading requires pip install -e '.[notebook]'") from exc
        signals = file_reader(path, select_type="images", lazy=True, stack_group=False)
        handles = {}
        try:
            for signal in signals:
                data = signal["data"]
                handle = get_file_handle(data, warn=False) if hasattr(data, "dask") else None
                if handle is not None:
                    handles[id(handle)] = handle
            if not signals:
                raise ValueError("EMD file contains no supported image datasets")
            if emd_signal_index is None:
                if len(signals) != 1:
                    choices = "; ".join(
                        f"{i}: {s.get('metadata', {}).get('General', {}).get('title', '?')} "
                        f"shape={s['data'].shape}"
                        for i, s in enumerate(signals)
                    )
                    raise ValueError(f"Set EMD_SIGNAL_INDEX to select a dataset: {choices}")
                emd_signal_index = 0
            if not 0 <= emd_signal_index < len(signals):
                raise ValueError(f"EMD_SIGNAL_INDEX must be between 0 and {len(signals) - 1}")
            signal = signals[emd_signal_index]
            array = signal["data"]
            navigation_dims = array.ndim - 2
            if navigation_dims > 0:
                if emd_frame_index is None:
                    if any(size != 1 for size in array.shape[:-2]):
                        raise ValueError(
                            f"EMD dataset shape={array.shape}: set EMD_FRAME_INDEX to select "
                            "one image; use a tuple for multiple navigation dimensions"
                        )
                    indices = (0,) * navigation_dims
                else:
                    indices = (
                        (emd_frame_index,) if isinstance(emd_frame_index, int) else emd_frame_index
                    )
                    if len(indices) != navigation_dims or not all(
                        isinstance(i, int) for i in indices
                    ):
                        raise ValueError(
                            f"EMD_FRAME_INDEX requires {navigation_dims} integer indices"
                        )
                array = array[indices]
            elif emd_frame_index is not None:
                raise ValueError("EMD_FRAME_INDEX is set but the selected dataset is already 2D")
            if hasattr(array, "compute"):
                array = array.compute()
            axes = tuple(
                {**axis, "index_in_array": axis["index_in_array"] - max(0, navigation_dims)}
                for axis in signal.get("axes", [])
                if axis.get("index_in_array", -1) >= max(0, navigation_dims)
            )
            metadata = signal.get("metadata", {})
        finally:
            for handle in handles.values():
                handle.close()
    elif suffix in {".dm3", ".dm4"}:
        try:
            from rsciio.digitalmicrograph import file_reader as dm_reader
        except ImportError as exc:
            raise RuntimeError("DM loading requires pip install -e '.[notebook]'") from exc
        signals = [s for s in dm_reader(path) if np.ndim(s["data"]) >= 2]
        if not signals:
            raise ValueError("DM file contains no image")
        signal = signals[0]
        array = np.asarray(signal["data"])
        navigation_dims = array.ndim - 2
        if navigation_dims > 0:
            if emd_frame_index is None:
                if any(size != 1 for size in array.shape[:-2]):
                    raise ValueError(
                        f"DM dataset shape={array.shape}: set EMD_FRAME_INDEX to select one image"
                    )
                indices = (0,) * navigation_dims
            else:
                indices = (
                    (emd_frame_index,) if isinstance(emd_frame_index, int) else emd_frame_index
                )
                if len(indices) != navigation_dims or not all(isinstance(i, int) for i in indices):
                    raise ValueError(f"EMD_FRAME_INDEX requires {navigation_dims} integer indices")
            array = array[indices]
        elif emd_frame_index is not None:
            raise ValueError("EMD_FRAME_INDEX is set but the DM image is already 2D")
        axes = tuple(
            {
                **axis,
                "units": _repair_unit(axis.get("units")),
                "index_in_array": axis["index_in_array"] - max(0, navigation_dims),
            }
            for axis in signal.get("axes", [])
            if axis.get("index_in_array", -1) >= max(0, navigation_dims)
        )
        metadata = signal.get("metadata", {})
    elif suffix in {".tif", ".tiff"}:
        import tifffile

        axes, metadata = read_tiff_metadata(path)
        array = tifffile.imread(path)
        if array.ndim == 3 and array.shape[-1] in (3, 4):
            array = array[..., :3].mean(axis=-1)
    elif suffix == ".npy":
        array = np.load(path)
    elif suffix == ".npz":
        with np.load(path) as archive:
            if len(archive.files) != 1:
                raise ValueError("NPZ input must contain exactly one array")
            array = archive[archive.files[0]]
    else:
        import imageio.v3 as iio

        array = iio.imread(path)
        if array.ndim == 3 and array.shape[-1] in (3, 4):
            array = array[..., :3].mean(axis=-1)
    if np.iscomplexobj(array):
        raise ValueError(
            "Complex FFT datasets need explicit reconstruction; load the original image"
        )
    array = np.asarray(array, dtype=float)
    if array.ndim != 2 or not array.size:
        raise ValueError(f"Expected a nonempty 2D image, got shape {array.shape}")
    return LoadedImage(array, axes, metadata)
