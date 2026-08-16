import pytest

from crystal_resolver.search import _records_from_client_result


def test_parse_client_result_shape():
    filter_string = 'chemical_formula_reduced = "Fe2O3"'
    result = {
        "structures": {
            filter_string: {
                "https://www.crystallography.net/cod/optimade/v1": {
                    "data": [
                        {
                            "id": "123",
                            "type": "structures",
                            "attributes": {"chemical_formula_reduced": "Fe2O3"},
                        }
                    ]
                }
            }
        }
    }
    records = _records_from_client_result(result, filter_string)
    assert len(records) == 1
    assert records[0].provider == "cod"
    assert records[0].structure_id == "123"


def test_formula_normalization_requires_optional_runtime_dependencies():
    pytest.importorskip("pymatgen")
    from crystal_resolver.search import optimade_formula

    assert optimade_formula("Na4Fe3(PO4)2(P2O7)") == "Fe3Na4O14P4"
