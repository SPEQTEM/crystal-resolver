from __future__ import annotations

from dataclasses import dataclass, field

from .cluster import FamilyMatcherConfig, cluster_structure_families
from .cod import canonicalize_cod_records
from .models import ResolutionResult
from .search import OptimadeSearch


@dataclass(slots=True)
class CrystalStructureResolver:
    """High-level deterministic crystal-structure resolver."""

    search: OptimadeSearch = field(default_factory=OptimadeSearch)
    matcher: FamilyMatcherConfig = field(default_factory=FamilyMatcherConfig)
    exclude_cod_statuses: frozenset[str] = frozenset({"retracted", "errors"})

    def resolve_formula(self, formula: str) -> ResolutionResult:
        normalized_formula, raw_records = self.search.search_formula(formula)

        canonicalized = canonicalize_cod_records(
            raw_records,
            fetch_cod_by_id=self.search.fetch_cod_by_id,
            exclude_statuses=self.exclude_cod_statuses,
        )
        families = cluster_structure_families(canonicalized.candidates, config=self.matcher)

        return ResolutionResult(
            query_formula=formula,
            optimade_formula=normalized_formula,
            raw_records=raw_records,
            canonical_candidates=canonicalized.candidates,
            families=families,
            dropped_records=canonicalized.dropped,
        )
