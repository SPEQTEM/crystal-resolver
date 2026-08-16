from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .cod import is_cod, parse_cod_metadata
from .models import CanonicalCandidate, StructureFamily


@dataclass(slots=True, frozen=True)
class FamilyMatcherConfig:
    """Explicit structure-family matching tolerances.

    These are prototype defaults, not yet scientifically calibrated. ``scale=False`` is
    deliberate: experimental cell-volume differences should not be erased wholesale.
    """

    ltol: float = 0.05
    stol: float = 0.30
    angle_tol: float = 3.0
    primitive_cell: bool = True
    scale: bool = False


def _load_matcher_dependencies():
    try:
        from optimade.adapters.structures import Structure as OptimadeStructure
        from pymatgen.analysis.structure_matcher import StructureMatcher
        from pymatgen.core import Structure as PymatgenStructure
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise RuntimeError(
            "Structure clustering requires 'optimade' and 'pymatgen'."
        ) from exc
    return OptimadeStructure, StructureMatcher, PymatgenStructure


def _to_pymatgen(candidate: CanonicalCandidate):
    OptimadeStructure, _, PymatgenStructure = _load_matcher_dependencies()
    converted = OptimadeStructure(candidate.record.resource).as_pymatgen
    if not isinstance(converted, PymatgenStructure):
        raise ValueError(f"{candidate.key} is not a periodic pymatgen Structure")
    return converted


def candidate_score(candidate: CanonicalCandidate) -> tuple[int, int, int, str]:
    """Deterministic representative preference within an already-matched family.

    COD gets highest provenance priority. Experimental OPTIMADE origin and populated
    semantic metadata then break ties. This is deliberately not a crystallographic
    refinement-quality score.
    """

    record = candidate.record
    cod_bonus = 1 if is_cod(record) else 0
    experimental_bonus = 1 if record.optimization_type == "experimental" else 0
    metadata_score = 0
    if is_cod(record):
        metadata = parse_cod_metadata(record.attributes)
        metadata_score = sum(
            value is not None and value != ""
            for value in (
                metadata.title,
                metadata.doi,
                metadata.method,
                metadata.cell_temperature_K,
                metadata.diffraction_temperature_K,
                metadata.cell_pressure_kPa,
                metadata.diffraction_pressure_kPa,
            )
        )
        if (metadata.status or "").lower() == "warnings":
            metadata_score -= 1
    return cod_bonus, experimental_bonus, metadata_score, record.key


def cluster_structure_families(
    candidates: list[CanonicalCandidate],
    *,
    config: FamilyMatcherConfig | None = None,
) -> list[StructureFamily]:
    if not candidates:
        return []

    config = config or FamilyMatcherConfig()
    _, StructureMatcher, _ = _load_matcher_dependencies()
    matcher = StructureMatcher(
        ltol=config.ltol,
        stol=config.stol,
        angle_tol=config.angle_tol,
        primitive_cell=config.primitive_cell,
        scale=config.scale,
    )

    structures: list[Any] = []
    candidate_by_object_id: dict[int, CanonicalCandidate] = {}
    for candidate in candidates:
        structure = _to_pymatgen(candidate)
        structures.append(structure)
        candidate_by_object_id[id(structure)] = candidate

    grouped_structures = matcher.group_structures(structures)
    families: list[StructureFamily] = []
    for group in grouped_structures:
        members = [candidate_by_object_id[id(structure)] for structure in group]
        representative = max(members, key=candidate_score)
        families.append(StructureFamily(representative=representative, members=members))

    families.sort(key=lambda family: (-len(family.members), family.representative.key))
    return families
