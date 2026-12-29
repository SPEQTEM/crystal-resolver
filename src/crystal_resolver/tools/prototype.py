"""AFLOW prototype identification for crystal structures.

Matches a pymatgen ``Structure`` against the AFLOW Library of Crystallographic
Prototypes (aflow-org/aflow_prototype_encyclopedia, Apache-2.0, vendored as
``data/aflow_prototypes.json``) using space group number, Pearson symbol and
generic (ANX) stoichiometry. This is a classification aid, not a proof of
structural identity: ambiguous cases return all candidate labels.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

_DATA = Path(__file__).resolve().parent.parent / "data" / "aflow_prototypes.json"

_SYSTEM_LETTER = {
    "triclinic": "a",
    "monoclinic": "m",
    "orthorhombic": "o",
    "tetragonal": "t",
    "trigonal": "h",
    "hexagonal": "h",
    "cubic": "c",
}


@lru_cache(maxsize=1)
def _entries() -> list[dict[str, Any]]:
    with open(_DATA, encoding="utf-8") as handle:
        return json.load(handle)["entries"]


def _generic_formula(structure) -> str:
    """ANX-style generic formula, species ordered alphabetically by symbol (AFLOW convention)."""
    composition = structure.composition.reduced_composition
    species = sorted(composition.elements, key=lambda e: e.symbol)
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    parts = []
    for letter, element in zip(letters, species, strict=False):
        amount = composition[element]
        ratio = int(round(amount))
        parts.append(letter if ratio == 1 else f"{letter}{ratio}")
    return "".join(parts)


def _pearson_symbol(structure, sga) -> str:
    """Pearson symbol: centering + crystal-system letter + atoms per Bravais cell."""
    symbol = sga.get_space_group_symbol()
    centering = symbol[0].upper()
    if centering in ("A", "B"):
        centering = "C"
    system = sga.get_lattice_type()
    letter = _SYSTEM_LETTER.get(system, "a")
    if centering == "R":
        # Pearson counts atoms in the primitive rhombohedral cell.
        count = len(sga.get_primitive_standard_structure())
        return f"hR{count}"
    count = len(sga.get_conventional_standard_structure())
    return f"{centering.lower()}{letter}{count}"


def identify_prototype(structure, symprec: float = 0.05) -> dict[str, Any] | None:
    """Best-effort AFLOW prototype match for ``structure``.

    Returns ``None`` when symmetry analysis fails. Otherwise a dict with
    ``label``, ``title``, ``prototype``, ``mineral``, ``strukturbericht`` of the
    first candidate plus ``candidates`` (all matching labels) and the computed
    ``space_group``, ``pearson`` and ``generic`` keys used for matching.
    """
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    try:
        sga = SpacegroupAnalyzer(structure, symprec=symprec)
        sg = sga.get_space_group_number()
        pearson = _pearson_symbol(structure, sga)
        generic = _generic_formula(structure)
    except Exception:
        return None

    candidates = [
        entry for entry in _entries()
        if entry["sg"] == sg and entry["pearson"] == pearson and entry["generic"] == generic
    ]
    if not candidates:
        return {
            "match": None,
            "candidates": [],
            "space_group": sg,
            "pearson": pearson,
            "generic": generic,
        }
    first = candidates[0]
    return {
        "match": {
            "label": first["label"],
            "title": first["title"],
            "prototype": first["prototype"],
            "mineral": first["mineral"],
            "strukturbericht": first["strukturbericht"],
        },
        "candidates": [entry["label"] for entry in candidates],
        "space_group": sg,
        "pearson": pearson,
        "generic": generic,
    }


def prototype_label_text(result: dict[str, Any] | None) -> str | None:
    """Short human-readable label for tables (mineral name or prototype title)."""
    if not result or not result.get("match"):
        return None
    match = result["match"]
    text = match.get("mineral") or match.get("prototype") or match.get("title")
    if not text:
        return None
    text = re.sub(r"\$[^$]*\$", "", str(text))  # strip TeX math
    text = re.sub(r"[_*{}]", "", text)
    return re.sub(r"\s+", " ", text).strip()[:80] or None
