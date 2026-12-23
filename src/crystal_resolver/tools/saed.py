"""Single-crystal electron diffraction (SAED) zone-axis patterns.

Thin wrapper around pymatgen's ``ElectronDiffractionCalculator`` so the dashboard
never re-implements diffraction physics. Intensities are kinematical
approximations (structure factors), not dynamical calculations.
"""

from __future__ import annotations

from typing import Any


def zone_axis_pattern(
    structure,
    zone_axis: tuple[int, int, int],
    voltage: float = 300.0,
    two_theta_max: float = 10.0,
) -> list[dict[str, Any]]:
    """Kinematical SAED pattern of ``structure`` along ``zone_axis`` ([u v w]).

    Returns spots as dicts with ``hkl``, ``q`` (Å⁻¹), ``x``/``y`` (detector-plane
    coordinates, Å⁻¹) and relative ``intensity``, sorted by q.
    """
    from pymatgen.analysis.diffraction.tem import ElectronDiffractionCalculator

    if len(zone_axis) != 3 or not all(int(v) == v for v in zone_axis):
        raise ValueError("zone_axis must be three integers [u v w]")
    u, v, w = (int(x) for x in zone_axis)
    if (u, v, w) == (0, 0, 0):
        raise ValueError("zone_axis [0 0 0] is not a valid zone axis")
    calc = ElectronDiffractionCalculator(voltage)
    pattern = calc.get_pattern(
        structure, zone_axis=[u, v, w], two_theta_range=(0.0, two_theta_max)
    )
    spots = []
    for s in pattern.spots:
        hkl = tuple(int(x) for x in s.hkl.hkl) if hasattr(s.hkl, "hkl") else tuple(int(x) for x in s.hkl)
        q = float(getattr(s, "q", 0.0) or 0.0)
        spots.append({
            "hkl": list(hkl),
            "q": q,
            "x": float(s.x),
            "y": float(s.y),
            "intensity": float(s.intensity),
        })
    spots.sort(key=lambda r: r["q"])
    return spots
