from __future__ import annotations

from collections.abc import Sequence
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

    def resolve_elements(self, elements: Sequence[str]) -> ResolutionResult:
        """Resolve candidate structures containing exactly the given elements.

        Records whose declared OPTIMADE ``elements`` differ from the request are
        reported as dropped, not silently kept.
        """
        filter_string, raw_records = self.search.search_elements(elements)
        wanted = {str(element).strip() for element in elements}
        kept: list = []
        element_dropped: list = []
        for record in raw_records:
            declared = record.attributes.get("elements")
            if declared is not None and {str(element) for element in declared} != wanted:
                element_dropped.append((record, "declared elements differ from the request"))
            else:
                kept.append(record)

        canonicalized = canonicalize_cod_records(
            kept,
            fetch_cod_by_id=self.search.fetch_cod_by_id,
            exclude_statuses=self.exclude_cod_statuses,
        )
        families = cluster_structure_families(canonicalized.candidates, config=self.matcher)

        return ResolutionResult(
            query_formula="elements:" + ",".join(sorted(wanted)),
            optimade_formula=filter_string,
            raw_records=raw_records,
            canonical_candidates=canonicalized.candidates,
            families=families,
            dropped_records=[*element_dropped, *canonicalized.dropped],
        )
