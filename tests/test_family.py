import pytest

pytest.importorskip("pymatgen")
pytest.importorskip("optimade")

from optimade.adapters.structures import Structure as OptimadeStructure
from optimade.adapters.structures.pymatgen import from_pymatgen
from pymatgen.core import Lattice, Structure

from crystal_resolver.cluster import FamilyMatcherConfig, cluster_structure_families
from crystal_resolver.models import CandidateRecord, CanonicalCandidate


def candidate(record_id: str, a: float):
    pmg = Structure(Lattice.cubic(a), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    attrs = from_pymatgen(pmg).model_dump(mode="json")
    resource = {"id": record_id, "type": "structures", "attributes": attrs}
    # Validate the test fixture through OPTIMADE's own adapter/model.
    OptimadeStructure(resource)
    return CanonicalCandidate(
        CandidateRecord(
            provider="test",
            provider_url="https://example.invalid/optimade",
            structure_id=record_id,
            attributes=attrs,
            resource=resource,
        )
    )


def test_near_identical_cells_cluster_without_volume_scaling():
    candidates = [candidate("a", 5.640), candidate("b", 5.655), candidate("c", 6.20)]
    families = cluster_structure_families(
        candidates,
        config=FamilyMatcherConfig(ltol=0.02, stol=0.2, angle_tol=1.0, scale=False),
    )
    sizes = sorted(len(family.members) for family in families)
    assert sizes == [1, 2]
