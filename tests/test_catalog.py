"""Catalogue tests use fixed OPTIMADE records, not live database services."""

from crystal_resolver.catalog import (
    Database, catalog_summary, export_candidate, filter_catalog, record_origin, resolve_catalog,
)
from crystal_resolver.models import CandidateRecord, CanonicalCandidate, ResolutionResult, StructureFamily
from crystal_resolver.search import COD_BASE_URL, OptimadeSearch


def candidate(identifier, *, doi=None, origin=None, cod=True, aliases=()):
    attributes = {
        "last_modified": "2020-01-01T00:00:00Z",
        "chemical_formula_reduced": "ClNa",
        "elements": ["Cl", "Na"], "nelements": 2, "nsites": 2,
        "lattice_vectors": [[4.0, 0, 0], [0, 4.0, 0], [0, 0, 4.0]],
        "cartesian_site_positions": [[0, 0, 0], [2, 2, 2]],
        "species": [
            {"name": "Na", "chemical_symbols": ["Na"], "concentration": [1.0]},
            {"name": "Cl", "chemical_symbols": ["Cl"], "concentration": [1.0]},
        ],
        "species_at_sites": ["Na", "Cl"],
        "dimension_types": [1, 1, 1],
        "nperiodic_dimensions": 3,
        "structure_features": [],
    }
    if cod:
        attributes.update(_cod_doi=doi, _cod_robs=0.03)
    if origin:
        attributes["optimization_type"] = origin
    resource = {"id": identifier, "type": "structures", "attributes": attributes}
    record = CandidateRecord(
        "cod" if cod else "example", COD_BASE_URL if cod else "https://example.org",
        identifier, attributes, resource,
    )
    return CanonicalCandidate(record, list(aliases))


def test_publications_not_records_or_aliases():
    alias = candidate("alias", doi="10.1234/alias").record
    a = candidate("a", doi="https://doi.org/10.1234/X", aliases=[alias])
    b = candidate("b", doi="10.1234/x")
    c = candidate("c", origin="local", cod=False)
    result = ResolutionResult("NaCl", "ClNa", [alias, a.record, b.record, c.record],
                              [a, b, c], [StructureFamily(a, [a, b, c])])
    summary = catalog_summary(result)
    family = summary["families"][0]
    assert (summary["raw_count"], summary["canonical_count"], summary["family_count"]) == (4, 3, 1)
    assert family["member_count"] == 3
    assert family["alias_count"] == 1
    assert family["publication_count"] == 1
    assert family["unknown_publication_count"] == 1
    assert family["origin_counts"] == {"experimental": 2, "theoretical": 1}
    exported = export_candidate(result, b.key)
    assert exported["record"]["key"] == b.key
    assert "_cell_length_a" in exported["cif"]


def test_unknown_origin_is_not_theoretical():
    assert record_origin(candidate("unknown", cod=False))[0] == "unknown"
    assert record_origin(candidate("hybrid", cod=False, origin="hybrid"))[0] == "hybrid"
    assert record_origin(candidate("none", cod=False, origin="none"))[0] == "unknown"


def test_explicit_databases_and_truncated_search(monkeypatch):
    url = "https://example.org/optimade"
    record = candidate("one", cod=False, origin="global").record

    class FakeClient:
        def get(self, *, filter, endpoint, response_fields):
            assert "optimization_type" in response_fields
            return {"structures": {filter: {url: {
                "data": [record.resource], "links": {"next": "next-page"},
                "errors": [],
            }}}}

    def client(self, *, base_urls=None):
        assert base_urls == [url]
        return FakeClient()

    monkeypatch.setattr(OptimadeSearch, "_client", client)
    result, summary = resolve_catalog("NaCl", "formula", [Database("db", "Example", "ex", url)],
                                      max_results_per_provider=1)
    assert len(result.families) == 1
    assert summary["partial"]
    assert summary["database_reports"][0]["possibly_truncated"]
    assert summary["database_reports"][0]["retrieved"] == 1


def test_filters_apply_to_the_same_member_and_select_matching_representative():
    a = candidate("a", doi="10.1234/one")
    b = candidate("b", origin="local", cod=False)
    result = ResolutionResult("NaCl", "ClNa", [a.record, b.record],
                              [a, b], [StructureFamily(a, [a, b])])
    summary = catalog_summary(result)
    rows = filter_catalog(summary, origins=["theoretical"])
    assert rows[0]["matching_count"] == 1
    assert rows[0]["matching_representative"] == b.key
    assert rows[0]["publication_count"] == 1
    assert rows[0]["matching_publication_count"] == 0
    assert filter_catalog(summary, origins=["theoretical"], has_doi=True) == []
    assert filter_catalog(summary, max_robs=0.01) == []
    assert filter_catalog(summary, max_robs=0.01, include_missing_robs=True)[0]["matching_representative"] == b.key
