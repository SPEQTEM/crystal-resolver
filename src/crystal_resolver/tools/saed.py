"""Single-crystal electron diffraction (SAED) zone-axis patterns.

Thin wrapper around pymatgen's TEM diffraction calculator so the dashboard
never re-implements diffraction physics. Supports both the current
``TEMCalculator`` API (pymatgen >= 2024, where ``ElectronDiffractionCalculator``
was removed) and the legacy calculator. Intensities are kinematical
approximations (structure factors), not dynamical calculations.
"""

from __future__ import annotations

import math
from typing import Any


def zone_axis_pattern(
    structure,
    zone_axis: tuple[int, int, int],
    voltage: float = 300.0,
    two_theta_max: float = 10.0,
    camera_length: float = 73.0,
) -> list[dict[str, Any]]:
    """Kinematical SAED pattern of ``structure`` along ``zone_axis`` ([u v w]).

    ``camera_length`` is the effective camera length in cm (default 73 cm,
    i.e. roughly 730 mm). It scales the film coordinates; the derived q values
    are independent of it. Returns spots as dicts with ``hkl``, ``q`` (Å⁻¹),
    ``x``/``y`` (detector-plane coordinates, Å⁻¹) and relative ``intensity``,
    sorted by q.
    """
    if len(zone_axis) != 3 or not all(int(v) == v for v in zone_axis):
        raise ValueError("zone_axis must be three integers [u v w]")
    u, v, w = (int(x) for x in zone_axis)
    if (u, v, w) == (0, 0, 0):
        raise ValueError("zone_axis [0 0 0] is not a valid zone axis")

    from pymatgen.analysis.diffraction import tem as tem_mod

    if hasattr(tem_mod, "TEMCalculator"):
        return _pattern_tem_calculator(tem_mod.TEMCalculator, structure, (u, v, w), voltage, two_theta_max, camera_length)
    if hasattr(tem_mod, "ElectronDiffractionCalculator"):
        return _pattern_legacy(tem_mod.ElectronDiffractionCalculator, structure, (u, v, w), voltage, two_theta_max)
    raise RuntimeError("no TEM diffraction calculator available in this pymatgen version")


def _pattern_tem_calculator(calc_cls, structure, zone, voltage, two_theta_max, camera_length):
    # TEMCalculator takes the zone axis as beam_direction; get_pattern returns a
    # DataFrame whose Position column is in film coordinates (cm at camera_length).
    calc = calc_cls(voltage=voltage, beam_direction=zone, camera_length=camera_length)
    table = calc.get_pattern(structure)
    lam = float(calc.wavelength_rel())  # angstrom
    cam = float(calc.camera_length)  # cm, same unit as the Position values
    spots = []
    for _, row in table.iterrows():
        pos = row["Position"]
        hkl = tuple(int(x) for x in row["(hkl)"])
        x, y = float(pos[0]), float(pos[1])
        spots.append({
            "hkl": list(hkl),
            "q": math.hypot(x, y) / (cam * lam),
            "x": x / (cam * lam),
            "y": y / (cam * lam),
            "intensity": float(row["Intensity (norm)"]),
        })
    q_max = 2.0 * math.sin(math.radians(two_theta_max) / 2.0) / lam
    spots = [s for s in spots if s["q"] <= q_max]
    if spots:
        imax = max(s["intensity"] for s in spots)
        if imax > 0:
            spots.append({"hkl": [0, 0, 0], "q": 0.0, "x": 0.0, "y": 0.0, "intensity": imax})
    spots.sort(key=lambda s: s["q"])
    return spots


def _pattern_legacy(calc_cls, structure, zone, voltage, two_theta_max):
    calc = calc_cls(voltage)
    pattern = calc.get_pattern(structure, zone_axis=list(zone), two_theta_range=(0.0, two_theta_max))
    spots = []
    for s in pattern.spots:
        hkl = tuple(int(x) for x in s.hkl.hkl) if hasattr(s.hkl, "hkl") else tuple(int(x) for x in s.hkl)
        spots.append({
            "hkl": list(hkl),
            "q": float(getattr(s, "q", 0.0) or 0.0),
            "x": float(s.x),
            "y": float(s.y),
            "intensity": float(s.intensity),
        })
    spots.sort(key=lambda r: r["q"])
    return spots
