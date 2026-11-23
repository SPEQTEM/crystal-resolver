from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .cod import COD_FIELDS
from .models import CandidateRecord

COD_BASE_URL = "https://www.crystallography.net/cod/optimade"

COMMON_STRUCTURE_FIELDS: tuple[str, ...] = (
    "chemical_formula_reduced",
    "chemical_formula_hill",
    "chemical_formula_descriptive",
    "elements",
    "nelements",
    "nsites",
    "lattice_vectors",
    "cartesian_site_positions",
    "species",
    "species_at_sites",
    "dimension_types",
    "nperiodic_dimensions",
    "structure_features",
    "immutable_id",
    "last_modified",
)


def _load_dependencies():
    try:
        from optimade.client import OptimadeClient
        from pymatgen.core import Composition
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise RuntimeError(
            "crystal-resolver requires 'optimade' and 'pymatgen'. Install the project dependencies."
        ) from exc
    return OptimadeClient, Composition


def optimade_formula(formula: str) -> str:
    """Convert a user formula to reduced Hill notation expected by OPTIMADE."""

    _, Composition = _load_dependencies()
    composition = Composition(formula).reduced_composition
    return composition.hill_formula.replace(" ", "")


def exact_formula_filter(formula: str) -> tuple[str, str]:
    normalized = optimade_formula(formula)
    return normalized, f'chemical_formula_reduced = "{normalized}"'


def elements_filter(elements: Sequence[str]) -> str:
    """OPTIMADE filter matching structures containing exactly the given elements."""
    cleaned = tuple(dict.fromkeys(str(element).strip() for element in elements))
    if not cleaned or any(not element for element in cleaned):
        raise ValueError("elements must be a nonempty sequence of nonempty symbols")
    quoted = ", ".join(json.dumps(element) for element in cleaned)
    return f"elements HAS ALL {quoted} AND nelements = {len(cleaned)}"


def _provider_name(base_url: str) -> str:
    lowered = base_url.lower()
    if "crystallography.net/cod" in lowered:
        return "cod"
    if "crystallography.net/tcod" in lowered:
        return "tcod"
    return base_url.rstrip("/").split("//")[-1]


def _records_from_client_result(result: dict[str, Any], filter_string: str) -> list[CandidateRecord]:
    records: list[CandidateRecord] = []
    provider_payloads = result.get("structures", {}).get(filter_string, {})
    for provider_url, payload in provider_payloads.items():
        for resource in payload.get("data", []):
            attributes = resource.get("attributes") or {}
            records.append(
                CandidateRecord(
                    provider=_provider_name(provider_url),
                    provider_url=provider_url,
                    structure_id=str(resource["id"]),
                    attributes=attributes,
                    resource=resource,
                )
            )
    return records


@dataclass(slots=True)
class OptimadeSearch:
    """Federated OPTIMADE discovery with COD metadata enrichment."""

    include_providers: tuple[str, ...] | None = None
    exclude_providers: tuple[str, ...] | None = None
    max_results_per_provider: int = 250
    silent: bool = True

    def _client(self, *, base_urls: list[str] | None = None):
        OptimadeClient, _ = _load_dependencies()
        kwargs: dict[str, Any] = {
            "max_results_per_provider": self.max_results_per_provider,
            "silent": self.silent,
        }
        if base_urls is not None:
            kwargs["base_urls"] = base_urls
        else:
            if self.include_providers:
                kwargs["include_providers"] = [
                    provider for provider in self.include_providers if provider != "cod"
                ]
            # COD uses its own supported formula filter in the enrichment request.
            kwargs["exclude_providers"] = list(
                dict.fromkeys((*(self.exclude_providers or ()), "cod"))
            )
        return OptimadeClient(**kwargs)

    def _search_filter(self, filter_string: str, cod_filter_string: str) -> list[CandidateRecord]:
        records: list[CandidateRecord] = []
        if self.include_providers is None or any(
            provider != "cod" for provider in self.include_providers
        ):
            client = self._client()
            common_result = client.get(
                filter=filter_string,
                endpoint="structures",
                response_fields=list(COMMON_STRUCTURE_FIELDS),
            )
            records = _records_from_client_result(common_result, filter_string)

        include_cod = (
            (self.include_providers is None or "cod" in self.include_providers)
            and "cod" not in (self.exclude_providers or ())
        )
        if not include_cod:
            return records

        # COD is intentionally enriched in a second request. Provider-specific fields are
        # not portable response fields and should not be sent to unrelated databases.
        cod_client = self._client(base_urls=[COD_BASE_URL])
        cod_result = cod_client.get(
            filter=cod_filter_string,
            endpoint="structures",
            response_fields=[*COMMON_STRUCTURE_FIELDS, *COD_FIELDS],
        )
        enriched_cod = _records_from_client_result(cod_result, cod_filter_string)

        # Replace the federated COD projection with the richer COD projection.
        non_cod = [record for record in records if record.provider != "cod"]
        return [*enriched_cod, *non_cod]

    def search_formula(self, formula: str) -> tuple[str, list[CandidateRecord]]:
        normalized, filter_string = exact_formula_filter(formula)
        cod_filter = f'chemical_formula_hill = "{normalized}"'
        return normalized, self._search_filter(filter_string, cod_filter)

    def search_elements(self, elements: Sequence[str]) -> tuple[str, list[CandidateRecord]]:
        """Search providers for structures containing exactly ``elements``.

        Returns the OPTIMADE filter string and the matching records. The same filter is
        valid on COD, so COD records are enriched with COD fields like in
        :meth:`search_formula`.
        """
        filter_string = elements_filter(elements)
        return filter_string, self._search_filter(filter_string, filter_string)

    def fetch_cod_by_id(self, structure_id: str) -> CandidateRecord | None:
        filter_string = f'id = "{structure_id}"'
        client = self._client(base_urls=[COD_BASE_URL])
        result = client.get(
            filter=filter_string,
            endpoint="structures",
            response_fields=[*COMMON_STRUCTURE_FIELDS, *COD_FIELDS],
        )
        records = _records_from_client_result(result, filter_string)
        return records[0] if records else None
