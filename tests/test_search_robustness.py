"""Structure search: one unreadable record, provider errors and the elements fallback."""

import pytest

from crystal_resolver.models import CandidateRecord
from crystal_resolver.search import COD_BASE_URL, OptimadeSearch, _errors_from_client_result

pytest.importorskip("pymatgen")


def _nacl(
    structure_id: str, na_occupancy: float = 1.0, provider: str = "example"
) -> CandidateRecord:
    attributes = {
        "last_modified": "2020-01-01T00:00:00Z",
        "lattice_vectors": [[4.0, 0, 0], [0, 4.0, 0], [0, 0, 4.0]],
        "cartesian_site_positions": [[0, 0, 0], [2.0, 2.0, 2.0]],
        "species": [
            {"name": "Na", "chemical_symbols": ["Na"], "concentration": [na_occupancy]},
            {"name": "Cl", "chemical_symbols": ["Cl"], "concentration": [1.0]},
        ],
        "species_at_sites": ["Na", "Cl"],
        "dimension_types": [1, 1, 1],
        "nperiodic_dimensions": 3,
        "structure_features": [],
        "chemical_formula_reduced": "ClNa",
        "elements": ["Cl", "Na"],
        "nelements": 2,
        "nsites": 2,
    }
    resource = {"id": structure_id, "type": "structures", "attributes": attributes}
    return CandidateRecord(
        provider, f"https://{provider}.org/optimade", structure_id, attributes, resource
    )


class _FixedSearch:
    """A search that returns fixed records and reports provider errors, without network."""

    def __init__(self, records, errors=None):
        self.records, self.provider_errors, self.provider_notes = records, dict(errors or {}), []

    def search_formula(self, formula):
        return "ClNa", list(self.records)

    def fetch_cod_by_id(self, structure_id):  # pragma: no cover - no COD records here
        return None


def test_one_unconvertible_record_is_dropped_not_fatal():
    """Occupancies summing to more than 1 (as COD 4001846 / 4001848 for LiFePO4) used to raise
    in cluster_structure_families and abort the whole query."""
    from crystal_resolver.resolver import CrystalStructureResolver

    resolver = CrystalStructureResolver(search=_FixedSearch([_nacl("good"), _nacl("bad", 1.4)]))
    result = resolver.resolve_formula("NaCl")
    assert [c.key for c in result.canonical_candidates] == ["example:good"]
    assert len(result.families) == 1
    (dropped,) = [(r.key, reason) for r, reason in result.dropped_records]
    assert dropped[0] == "example:bad" and "more than 1" in dropped[1]


def test_provider_errors_reach_the_result_and_its_summary():
    from crystal_resolver.resolver import CrystalStructureResolver
    from crystal_resolver.serialization import result_summary

    errors = {"https://down.org/optimade": "503 - Service Unavailable"}
    result = CrystalStructureResolver(search=_FixedSearch([_nacl("good")], errors)).resolve_formula(
        "NaCl"
    )
    assert result.provider_errors == errors
    assert result_summary(result)["provider_errors"] == errors


def test_errors_are_read_from_the_client_payload():
    flt = 'chemical_formula_reduced = "ClNa"'
    result = {
        "structures": {
            flt: {
                "https://ok.org": {"data": [{"id": "1", "attributes": {}}], "errors": []},
                "https://down.org": {
                    "data": [],
                    "errors": ["ConnectError: not reachable", "second"],
                },
            }
        }
    }
    assert _errors_from_client_result(result, flt) == {
        "https://down.org": "ConnectError: not reachable"
    }


def test_providers_refusing_the_formula_filter_are_asked_by_elements(monkeypatch):
    from pymatgen.core import Composition

    from crystal_resolver import search

    refusing, down = "https://aflow.example/optimade", "https://down.example/optimade"
    calls = []

    class FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def get(self, **kwargs):
            flt, urls = kwargs["filter"], self.kwargs.get("base_urls")
            calls.append((tuple(urls or ("federated",)), flt))
            if urls == [COD_BASE_URL]:
                return {"structures": {flt: {COD_BASE_URL: {"data": []}}}}
            if urls is None:  # the federated formula query: one provider refuses, one is down
                return {
                    "structures": {
                        flt: {
                            refusing: {
                                "data": [],
                                "errors": ["501 - Not Implemented: filter not supported"],
                            },
                            down: {"data": [], "errors": ["503 - Service Unavailable"]},
                        }
                    }
                }
            assert urls == [refusing] and flt == 'elements HAS ALL "Cl", "Na" AND nelements = 2'
            same = {"id": "a", "attributes": {"chemical_formula_reduced": "ClNa"}}
            other = {"id": "b", "attributes": {"chemical_formula_reduced": "ClNa3"}}
            return {"structures": {flt: {refusing: {"data": [same, other]}}}}

    monkeypatch.setattr(search, "_load_dependencies", lambda: (FakeClient, Composition))
    finder = OptimadeSearch()
    normalized, records = finder.search_formula("NaCl")
    assert normalized == "ClNa"
    assert [r.structure_id for r in records] == ["a"]  # only the searched formula is kept
    assert finder.provider_errors == {down: "503 - Service Unavailable"}  # not retried: it is down
    assert len(finder.provider_notes) == 1 and "elements filter" in finder.provider_notes[0]
    assert not any(urls == (down,) for urls, _ in calls)

    finder.elements_fallback = False
    _, records = finder.search_formula("NaCl")
    assert records == [] and refusing in finder.provider_errors
