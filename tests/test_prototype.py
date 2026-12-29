"""Regression tests for AFLOW prototype identification (synthetic known structures)."""

import pytest
from pymatgen.core import Lattice, Structure

from crystal_resolver.tools.prototype import identify_prototype, prototype_label_text


def _match_label(result):
    assert result and result.get("match"), f"no prototype match: {result}"
    return result["match"]["label"]


def test_silicon_diamond():
    structure = Structure(Lattice.cubic(5.43), ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    result = identify_prototype(structure)
    assert _match_label(result).startswith("A_cF8_227")
    assert result["space_group"] == 227
    assert result["pearson"] == "cF8"


def test_mgo_rock_salt():
    structure = Structure(Lattice.cubic(4.21), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    result = identify_prototype(structure)
    assert _match_label(result).startswith("AB_cF8_225")
    assert "Rock Salt" in (result["match"]["title"] or "") or result["match"]["mineral"] == "halite"


def test_copper_fcc():
    structure = Structure(Lattice.cubic(3.61), ["Cu"], [[0, 0, 0]])
    result = identify_prototype(structure)
    assert _match_label(result).startswith("A_cF4_225")


def test_corundum_al2o3():
    structure = Structure.from_spacegroup(
        "R-3c", Lattice.hexagonal(4.754, 12.99), ["Al", "O"],
        [[0, 0, 0.352], [0.306, 0, 0.25]],
    )
    result = identify_prototype(structure)
    assert _match_label(result).startswith("A2B3_hR10_167")
    assert result["match"]["mineral"] == "corundum"


def test_perovskite_catio3():
    structure = Structure.from_spacegroup(
        "Pm-3m", Lattice.cubic(3.9), ["Ca", "Ti", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0]],
    )
    result = identify_prototype(structure)
    assert _match_label(result).startswith("AB3C_cP5_221")
    assert "Perovskite" in (result["match"]["title"] or "")


def test_rutile_tio2():
    structure = Structure.from_spacegroup(
        "P4_2/mnm", Lattice.tetragonal(4.594, 2.959), ["Ti", "O"],
        [[0, 0, 0], [0.305, 0.305, 0]],
    )
    result = identify_prototype(structure)
    assert _match_label(result).startswith("A2B_tP6_136")
    assert "Rutile" in (result["match"]["title"] or "")


def test_spinel_mgal2o4():
    structure = Structure.from_spacegroup(
        "Fd-3m", Lattice.cubic(8.08), ["Mg", "Al", "O"],
        [[0.125, 0.125, 0.125], [0.5, 0.5, 0.5], [0.262, 0.262, 0.262]],
    )
    result = identify_prototype(structure)
    assert result is not None
    if result.get("match"):
        assert result["match"]["label"].startswith("A2BC4_cF56_227")


def test_label_text_strips_tex():
    result = identify_prototype(Structure(Lattice.cubic(5.43), ["Si", "Si"], [[0, 0, 0], [0.25, 0.25, 0.25]]))
    text = prototype_label_text(result)
    assert text and "$" not in text and "{" not in text
