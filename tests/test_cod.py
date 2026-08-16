from crystal_resolver.cod import canonicalize_cod_records, parse_cod_metadata
from crystal_resolver.models import CandidateRecord


def rec(record_id: str, **attrs):
    attributes = {
        "chemical_formula_reduced": "Fe2O3",
        "_cod_status": None,
        **attrs,
    }
    return CandidateRecord(
        provider="cod",
        provider_url="https://www.crystallography.net/cod/optimade",
        structure_id=record_id,
        attributes=attributes,
        resource={"id": record_id, "type": "structures", "attributes": attributes},
    )


def test_parse_cod_semantic_metadata():
    metadata = parse_cod_metadata(
        {
            "_cod_optimal": 150,
            "_cod_duplicateof": 100,
            "_cod_celltemp": 293.0,
            "_cod_diffrpressure": 101.3,
            "_cod_title": "Example structure",
        }
    )
    assert metadata.optimal_id == "150"
    assert metadata.duplicate_of == "100"
    assert metadata.cell_temperature_K == 293.0
    assert metadata.diffraction_pressure_kPa == 101.3
    assert metadata.title == "Example structure"


def test_cod_preferences_resolve_before_clustering():
    records = [
        rec("101", _cod_optimal=150),
        rec("102", _cod_duplicateof=101),
        rec("150"),
        rec("201"),
    ]
    result = canonicalize_cod_records(records)

    by_id = {candidate.record.structure_id: candidate for candidate in result.candidates}
    assert set(by_id) == {"150", "201"}
    assert {record.structure_id for record in by_id["150"].collapsed_records} == {"101", "102"}
    assert "COD_OPTIMAL" in by_id["150"].canonicalization_reasons
    assert "COD_DUPLICATE" in by_id["150"].canonicalization_reasons


def test_missing_preferred_record_is_fetched():
    source = rec("101", _cod_optimal=150)
    fetched = []

    def fetch(record_id: str):
        fetched.append(record_id)
        return rec(record_id) if record_id == "150" else None

    result = canonicalize_cod_records([source], fetch_cod_by_id=fetch)
    assert fetched == ["150"]
    assert [candidate.record.structure_id for candidate in result.candidates] == ["150"]
    assert [record.structure_id for record in result.candidates[0].collapsed_records] == ["101"]


def test_retracted_and_error_records_are_removed():
    records = [
        rec("1", _cod_status="retracted"),
        rec("2", _cod_status="errors"),
        rec("3", _cod_status="warnings"),
        rec("4"),
    ]
    result = canonicalize_cod_records(records)
    assert {candidate.record.structure_id for candidate in result.candidates} == {"3", "4"}
    assert {record.structure_id for record, _ in result.dropped} == {"1", "2"}


def test_optimal_takes_precedence_over_duplicate():
    records = [
        rec("10", _cod_duplicateof=20, _cod_optimal=30),
        rec("20"),
        rec("30"),
    ]
    result = canonicalize_cod_records(records)
    by_id = {candidate.record.structure_id: candidate for candidate in result.candidates}
    assert "30" in by_id
    assert "10" in {record.structure_id for record in by_id["30"].collapsed_records}
