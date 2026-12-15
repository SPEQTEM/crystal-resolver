from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class CandidateRecord:
    """One structure record returned by an OPTIMADE provider."""

    provider: str
    provider_url: str
    structure_id: str
    attributes: dict[str, Any]
    resource: dict[str, Any]

    @property
    def key(self) -> str:
        return f"{self.provider}:{self.structure_id}"

    @property
    def formula(self) -> str | None:
        return self.attributes.get("chemical_formula_reduced")

    @property
    def optimization_type(self) -> str | None:
        return self.attributes.get("optimization_type")


@dataclass(slots=True)
class CODMetadata:
    """Normalized subset of COD's OPTIMADE provider fields."""

    optimal_id: str | None = None
    duplicate_of: str | None = None
    status: str | None = None
    title: str | None = None
    doi: str | None = None
    authors: str | None = None
    journal: str | None = None
    year: int | None = None
    method: str | None = None
    radiation: str | None = None
    wavelength_angstrom: float | None = None
    cell_temperature_K: float | None = None
    cell_pressure_kPa: float | None = None
    diffraction_temperature_K: float | None = None
    diffraction_pressure_kPa: float | None = None
    thermal_history: str | None = None
    pressure_history: str | None = None
    flags: str | None = None
    robs: float | None = None
    rall: float | None = None
    rref: float | None = None
    ri: float | None = None
    wrobs: float | None = None
    wrall: float | None = None
    wrref: float | None = None
    gofobs: float | None = None
    gofall: float | None = None
    gofref: float | None = None


@dataclass(slots=True)
class CanonicalCandidate:
    """A record after provider-level canonicalization.

    ``collapsed_records`` are database records that were redirected to ``record`` by
    provider semantics. They are provenance, not independent confirmations.
    """

    record: CandidateRecord
    collapsed_records: list[CandidateRecord] = field(default_factory=list)
    canonicalization_reasons: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return self.record.key


@dataclass(slots=True)
class StructureFamily:
    """Independent canonical records judged structurally equivalent."""

    representative: CanonicalCandidate
    members: list[CanonicalCandidate]


@dataclass(slots=True)
class ResolutionResult:
    query_formula: str
    optimade_formula: str
    raw_records: list[CandidateRecord]
    canonical_candidates: list[CanonicalCandidate]
    families: list[StructureFamily]
    dropped_records: list[tuple[CandidateRecord, str]] = field(default_factory=list)
    provider_errors: dict[str, str] = field(default_factory=dict)
    provider_notes: list[str] = field(default_factory=list)
