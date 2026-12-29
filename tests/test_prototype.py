"""Regression tests for AFLOW prototype identification.

Test structures are explicit conventional cells generated from the AFLOW
prototype encyclopedia CIFs (aflow-org/aflow_prototype_encyclopedia,
Apache-2.0) by applying the full symmetry operation list of each CIF to its
asymmetric unit. This makes the tests independent of pymatgen/spglib origin
choice conventions (e.g. Fd-3m has two settings).
"""

from pymatgen.core import Lattice, Structure

from crystal_resolver.tools.prototype import identify_prototype, prototype_label_text

# Diamond Si, AFLOW A_cF8_227_a-001 (Fd-3m origin choice 2), 8 atoms.
SI_DIAMOND_CELL = Lattice.from_parameters(3.55, 3.55, 3.55, 90.0, 90.0, 90.0)
SI_DIAMOND_SITES = [
    ("Si", (0.125, 0.125, 0.125)),
    ("Si", (0.125, 0.625, 0.625)),
    ("Si", (0.375, 0.375, 0.875)),
    ("Si", (0.375, 0.875, 0.375)),
    ("Si", (0.625, 0.125, 0.625)),
    ("Si", (0.625, 0.625, 0.125)),
    ("Si", (0.875, 0.375, 0.375)),
    ("Si", (0.875, 0.875, 0.875)),
]

# fcc Cu, AFLOW A_cF4_225_a-001, 4 atoms.
CU_FCC_CELL = Lattice.from_parameters(3.61491, 3.61491, 3.61491, 90.0, 90.0, 90.0)
CU_FCC_SITES = [
    ("Cu", (0.0, 0.0, 0.0)),
    ("Cu", (0.0, 0.5, 0.5)),
    ("Cu", (0.5, 0.0, 0.5)),
    ("Cu", (0.5, 0.5, 0.0)),
]

# Rock-salt MgO, AFLOW AB_cF8_225_a_b-001 (ClNa prototype), 8 atoms.
MGO_ROCKSALT_CELL = Lattice.from_parameters(5.63931, 5.63931, 5.63931, 90.0, 90.0, 90.0)
MGO_ROCKSALT_SITES = [
    ("Mg", (0.0, 0.0, 0.0)),
    ("Mg", (0.0, 0.5, 0.5)),
    ("Mg", (0.5, 0.0, 0.5)),
    ("Mg", (0.5, 0.5, 0.0)),
    ("O", (0.0, 0.0, 0.5)),
    ("O", (0.0, 0.5, 0.0)),
    ("O", (0.5, 0.0, 0.0)),
    ("O", (0.5, 0.5, 0.5)),
]

# Cubic perovskite CaTiO3, AFLOW AB3C_cP5_221_a_c_b-001, 5 atoms.
PEROVSKITE_CELL = Lattice.from_parameters(3.795, 3.795, 3.795, 90.0, 90.0, 90.0)
PEROVSKITE_SITES = [
    ("Ca", (0.0, 0.0, 0.0)),
    ("O", (0.0, 0.5, 0.5)),
    ("O", (0.5, 0.0, 0.5)),
    ("O", (0.5, 0.5, 0.0)),
    ("Ti", (0.5, 0.5, 0.5)),
]

# Rutile TiO2, AFLOW A2B_tP6_136_f_a-001, 6 atoms.
RUTILE_CELL = Lattice.from_parameters(4.5922, 4.5922, 2.9574, 90.0, 90.0, 90.0)
RUTILE_SITES = [
    ("O", (0.19504, 0.80496, 0.5)),
    ("O", (0.30496, 0.30496, 0.0)),
    ("O", (0.69504, 0.69504, 0.0)),
    ("O", (0.80496, 0.19504, 0.5)),
    ("Ti", (0.0, 0.0, 0.0)),
    ("Ti", (0.5, 0.5, 0.5)),
]

# Corundum Al2O3, AFLOW A2B3_hR10_167_c_e-001, hexagonal cell with 30 atoms
# (10 in the primitive rhombohedral cell).
CORUNDUM_CELL = Lattice.from_parameters(4.7607, 4.7607, 12.9947, 90.0, 90.0, 120.0)
CORUNDUM_SITES = [
    ("Al", (0.0, 0.0, 0.14784)),
    ("Al", (0.0, 0.0, 0.35216)),
    ("Al", (0.0, 0.0, 0.64784)),
    ("Al", (0.0, 0.0, 0.85216)),
    ("Al", (0.333333, 0.666667, 0.018827)),
    ("Al", (0.333333, 0.666667, 0.314507)),
    ("Al", (0.333333, 0.666667, 0.518827)),
    ("Al", (0.333333, 0.666667, 0.814507)),
    ("Al", (0.666667, 0.333333, 0.185493)),
    ("Al", (0.666667, 0.333333, 0.481173)),
    ("Al", (0.666667, 0.333333, 0.685493)),
    ("Al", (0.666667, 0.333333, 0.981173)),
    ("O", (0.0, 0.3061, 0.75)),
    ("O", (0.0, 0.6939, 0.25)),
    ("O", (0.027233, 0.360567, 0.416667)),
    ("O", (0.027233, 0.666667, 0.916667)),
    ("O", (0.3061, 0.0, 0.75)),
    ("O", (0.3061, 0.3061, 0.25)),
    ("O", (0.333333, 0.360567, 0.916667)),
    ("O", (0.333333, 0.972767, 0.416667)),
    ("O", (0.360567, 0.027233, 0.083333)),
    ("O", (0.360567, 0.333333, 0.583333)),
    ("O", (0.639433, 0.666667, 0.416667)),
    ("O", (0.639433, 0.972767, 0.916667)),
    ("O", (0.666667, 0.027233, 0.583333)),
    ("O", (0.666667, 0.639433, 0.083333)),
    ("O", (0.6939, 0.0, 0.25)),
    ("O", (0.6939, 0.6939, 0.75)),
    ("O", (0.972767, 0.333333, 0.083333)),
    ("O", (0.972767, 0.639433, 0.583333)),
]

# Spinel MgAl2O4, AFLOW A2BC4_cF56_227_c_b_e-001, 56 atoms.
SPINEL_CELL = Lattice.from_parameters(8.0832, 8.0832, 8.0832, 90.0, 90.0, 90.0)
SPINEL_SITES = [
    ("Al", (0.0, 0.0, 0.0)),
    ("Al", (0.0, 0.25, 0.25)),
    ("Al", (0.0, 0.5, 0.5)),
    ("Al", (0.0, 0.75, 0.75)),
    ("Al", (0.25, 0.0, 0.25)),
    ("Al", (0.25, 0.25, 0.0)),
    ("Al", (0.25, 0.5, 0.75)),
    ("Al", (0.25, 0.75, 0.5)),
    ("Al", (0.5, 0.0, 0.5)),
    ("Al", (0.5, 0.25, 0.75)),
    ("Al", (0.5, 0.5, 0.0)),
    ("Al", (0.5, 0.75, 0.25)),
    ("Al", (0.75, 0.0, 0.75)),
    ("Al", (0.75, 0.25, 0.5)),
    ("Al", (0.75, 0.5, 0.25)),
    ("Al", (0.75, 0.75, 0.0)),
    ("Mg", (0.125, 0.125, 0.625)),
    ("Mg", (0.125, 0.625, 0.125)),
    ("Mg", (0.375, 0.375, 0.375)),
    ("Mg", (0.375, 0.875, 0.875)),
    ("Mg", (0.625, 0.125, 0.125)),
    ("Mg", (0.625, 0.625, 0.625)),
    ("Mg", (0.875, 0.375, 0.875)),
    ("Mg", (0.875, 0.875, 0.375)),
    ("O", (0.0124, 0.0124, 0.2376)),
    ("O", (0.0124, 0.2376, 0.0124)),
    ("O", (0.0124, 0.5124, 0.7376)),
    ("O", (0.0124, 0.7376, 0.5124)),
    ("O", (0.2376, 0.0124, 0.0124)),
    ("O", (0.2376, 0.2376, 0.2376)),
    ("O", (0.2376, 0.5124, 0.5124)),
    ("O", (0.2376, 0.7376, 0.7376)),
    ("O", (0.2624, 0.2624, 0.7624)),
    ("O", (0.2624, 0.4876, 0.9876)),
    ("O", (0.2624, 0.7624, 0.2624)),
    ("O", (0.2624, 0.9876, 0.4876)),
    ("O", (0.4876, 0.2624, 0.9876)),
    ("O", (0.4876, 0.4876, 0.7624)),
    ("O", (0.4876, 0.7624, 0.4876)),
    ("O", (0.4876, 0.9876, 0.2624)),
    ("O", (0.5124, 0.0124, 0.7376)),
    ("O", (0.5124, 0.2376, 0.5124)),
    ("O", (0.5124, 0.5124, 0.2376)),
    ("O", (0.5124, 0.7376, 0.0124)),
    ("O", (0.7376, 0.0124, 0.5124)),
    ("O", (0.7376, 0.2376, 0.7376)),
    ("O", (0.7376, 0.5124, 0.0124)),
    ("O", (0.7376, 0.7376, 0.2376)),
    ("O", (0.7624, 0.2624, 0.2624)),
    ("O", (0.7624, 0.4876, 0.4876)),
    ("O", (0.7624, 0.7624, 0.7624)),
    ("O", (0.7624, 0.9876, 0.9876)),
    ("O", (0.9876, 0.2624, 0.4876)),
    ("O", (0.9876, 0.4876, 0.2624)),
    ("O", (0.9876, 0.7624, 0.9876)),
    ("O", (0.9876, 0.9876, 0.7624)),
]


def _structure(cell, sites):
    return Structure(cell, [s for s, _ in sites], [c for _, c in sites])


def _match_label(result):
    assert result and result.get("match"), f"no prototype match: {result}"
    return result["match"]["label"]


def test_silicon_diamond():
    result = identify_prototype(_structure(SI_DIAMOND_CELL, SI_DIAMOND_SITES))
    assert _match_label(result).startswith("A_cF8_227")
    assert result["space_group"] == 227
    assert result["pearson"] == "cF8"
    assert result["match"]["mineral"] == "diamond"


def test_copper_fcc():
    result = identify_prototype(_structure(CU_FCC_CELL, CU_FCC_SITES))
    assert _match_label(result).startswith("A_cF4_225")
    assert result["space_group"] == 225
    assert result["pearson"] == "cF4"


def test_mgo_rock_salt():
    result = identify_prototype(_structure(MGO_ROCKSALT_CELL, MGO_ROCKSALT_SITES))
    assert _match_label(result).startswith("AB_cF8_225")
    assert result["pearson"] == "cF8"
    assert "Rock Salt" in (result["match"]["title"] or "") or result["match"]["mineral"] == "halite"


def test_perovskite_catio3():
    result = identify_prototype(_structure(PEROVSKITE_CELL, PEROVSKITE_SITES))
    assert _match_label(result).startswith("AB3C_cP5_221")
    assert result["pearson"] == "cP5"
    assert "Perovskite" in (result["match"]["title"] or "")


def test_rutile_tio2():
    result = identify_prototype(_structure(RUTILE_CELL, RUTILE_SITES))
    assert _match_label(result).startswith("A2B_tP6_136")
    assert result["pearson"] == "tP6"
    assert "Rutile" in (result["match"]["title"] or "")


def test_corundum_al2o3():
    result = identify_prototype(_structure(CORUNDUM_CELL, CORUNDUM_SITES))
    assert _match_label(result).startswith("A2B3_hR10_167")
    assert result["pearson"] == "hR10"
    assert result["match"]["mineral"] == "corundum"


def test_spinel_mgal2o4():
    result = identify_prototype(_structure(SPINEL_CELL, SPINEL_SITES))
    assert _match_label(result).startswith("A2BC4_cF56_227")
    assert result["pearson"] == "cF56"
    assert result["match"]["mineral"] == "spinel"


def test_label_text_strips_tex():
    result = identify_prototype(_structure(SI_DIAMOND_CELL, SI_DIAMOND_SITES))
    text = prototype_label_text(result)
    assert text and "$" not in text and "{" not in text
