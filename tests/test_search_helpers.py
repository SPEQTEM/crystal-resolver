import pytest

from crystal_resolver.search import (
    COD_BASE_URL,
    COMMON_STRUCTURE_FIELDS,
    OptimadeSearch,
    _records_from_client_result,
)


def test_common_response_fields_are_standard_optimade_attributes():
    from optimade.models import StructureResourceAttributes

    assert set(COMMON_STRUCTURE_FIELDS) <= set(StructureResourceAttributes.model_fields)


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

    assert optimade_formula("Na4Fe3(PO4)2(P2O7)") == "Fe3Na4O15P4"


@pytest.mark.parametrize(
    ("included", "excluded", "expected_providers"),
    [
        (None, None, ["federated", "cod"]),
        (("cod",), None, ["cod"]),
        (("mp",), None, ["federated"]),
        (None, ("cod",), ["federated"]),
    ],
)
def test_search_uses_supported_cod_filter_and_respects_provider_selection(
    monkeypatch, included, excluded, expected_providers
):
    from pymatgen.core import Composition

    from crystal_resolver import search

    calls = []

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def get(self, **kwargs):
            is_cod = self.kwargs.get("base_urls") == [COD_BASE_URL]
            calls.append("cod" if is_cod else "federated")
            if is_cod:
                assert kwargs["filter"] == 'chemical_formula_hill = "Fe3Na4O15P4"'
                assert "_cod_optimal" in kwargs["response_fields"]
            else:
                assert "cod" in self.kwargs["exclude_providers"]
                assert kwargs["filter"] == 'chemical_formula_reduced = "Fe3Na4O15P4"'
                assert set(kwargs["response_fields"]) == set(COMMON_STRUCTURE_FIELDS)
            provider_url = COD_BASE_URL if is_cod else "https://example.org/optimade"
            resource = {
                "id": "123",
                "attributes": {"chemical_formula_reduced": "Fe3Na4O15P4"},
            }
            return {
                "structures": {kwargs["filter"]: {provider_url: {"data": [resource]}}}
            }

    monkeypatch.setattr(search, "_load_dependencies", lambda: (FakeClient, Composition))
    normalized, records = OptimadeSearch(
        include_providers=included, exclude_providers=excluded
    ).search_formula("Na4Fe3(PO4)2(P2O7)")
    assert normalized == "Fe3Na4O15P4"
    assert calls == expected_providers
    assert len(records) == len(expected_providers)


def test_elements_filter_builds_exact_element_query():
    from crystal_resolver.search import elements_filter

    assert elements_filter(["O", "Nb"]) == 'elements HAS ALL "O", "Nb" AND nelements = 2'
    with pytest.raises(ValueError, match="nonempty"):
        elements_filter(())


def test_search_elements_uses_elements_filter_and_enriches_cod(monkeypatch):
    from pymatgen.core import Composition

    from crystal_resolver import search

    calls = []

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def get(self, **kwargs):
            is_cod = self.kwargs.get("base_urls") == [COD_BASE_URL]
            calls.append("cod" if is_cod else "federated")
            expected = 'elements HAS ALL "Nb", "O" AND nelements = 2'
            assert kwargs["filter"] == expected
            if is_cod:
                assert "_cod_optimal" in kwargs["response_fields"]
            else:
                assert "cod" in self.kwargs["exclude_providers"]
                assert set(kwargs["response_fields"]) == set(COMMON_STRUCTURE_FIELDS)
            provider_url = COD_BASE_URL if is_cod else "https://example.org/optimade"
            resource = {
                "id": "123",
                "attributes": {"elements": ["Nb", "O"], "nelements": 2},
            }
            return {"structures": {kwargs["filter"]: {provider_url: {"data": [resource]}}}}

    monkeypatch.setattr(search, "_load_dependencies", lambda: (FakeClient, Composition))
    filter_string, records = OptimadeSearch().search_elements(("Nb", "O"))
    assert filter_string == 'elements HAS ALL "Nb", "O" AND nelements = 2'
    assert calls == ["federated", "cod"]
    assert len(records) == 2
    assert {record.provider for record in records} == {"cod", "example.org/optimade"}
