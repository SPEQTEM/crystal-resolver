from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .cod import COD_FIELDS
from .models import CandidateRecord

COD_BASE_URL = "https://www.crystallography.net/cod/optimade"
COD_HTTP_URL = COD_BASE_URL.replace("https://", "http://", 1)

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


def _is_cod_url(base_url: str) -> bool:
    return "crystallography.net/cod" in base_url.lower()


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


def _errors_from_client_result(result: dict[str, Any], filter_string: str) -> dict[str, str]:
    """``{provider URL: first error message}`` for the providers that answered with errors.

    The OPTIMADE client reports a failing provider (down, timeout, unsupported filter) in the
    ``errors`` list of its payload, next to an empty ``data`` list. Without reading it, "provider
    failed" cannot be told apart from "no matching structures".
    """
    errors: dict[str, str] = {}
    provider_payloads = result.get("structures", {}).get(filter_string, {})
    for provider_url, payload in provider_payloads.items():
        messages = payload.get("errors") or []
        if messages:
            errors[provider_url] = str(messages[0])
    return errors


# Some providers refuse the formula filter (HTTP 501 "not implemented", e.g. AFLOW, TCOD) or time out
# on it, but answer a filter on the elements. They are asked again that way in ``search_formula``.
FORMULA_FILTER_FALLBACK_SIGNS: tuple[str, ...] = (
    "501 -",
    "not supported",
    "not implemented",
    "timeout",
    "504 -",
)


def _needs_elements_fallback(provider_url: str, error: str) -> bool:
    if "crystallography.net/cod" in provider_url.lower():
        return False  # COD is queried with its own supported filter
    lowered = error.lower()
    return any(sign.lower() in lowered for sign in FORMULA_FILTER_FALLBACK_SIGNS)


def _same_reduced_formula(attributes: dict[str, Any], normalized_formula: str) -> bool:
    """Whether a record has the searched composition (compared as reduced formulas)."""
    _, Composition = _load_dependencies()

    def reduced(value: Any) -> str | None:
        try:
            return Composition(str(value).replace(" ", "")).reduced_formula
        except Exception:  # noqa: BLE001 - an unparsable formula field: the next one is tried
            return None

    target = Composition(normalized_formula).reduced_formula
    for key in (
        "chemical_formula_reduced",
        "chemical_formula_hill",
        "chemical_formula_descriptive",
    ):
        found = reduced(attributes[key]) if attributes.get(key) else None
        if found is not None:
            return found == target
    return False


@dataclass(slots=True)
class OptimadeSearch:
    """Federated OPTIMADE discovery with COD metadata enrichment."""

    include_providers: tuple[str, ...] | None = None
    exclude_providers: tuple[str, ...] | None = None
    max_results_per_provider: int = 250
    silent: bool = True
    elements_fallback: bool = True
    database_urls: tuple[str, ...] | None = None
    http_timeout: float | None = None
    max_attempts: int | None = None
    request_origin: bool = False
    # Filled by each search: providers that answered with an error, and providers reached
    # only through the elements fallback.
    provider_errors: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    provider_notes: list[str] = field(default_factory=list, init=False, repr=False)
    provider_reports: dict[str, dict[str, Any]] = field(default_factory=dict, init=False, repr=False)

    def _get(self, client, filter_string: str, response_fields: list[str]) -> list[CandidateRecord]:
        fields = list(response_fields)
        request_origin = self.request_origin and not any(f.startswith("_cod_") for f in fields)
        if request_origin:
            fields.append("optimization_type")
        result = client.get(
            filter=filter_string, endpoint="structures", response_fields=fields
        )
        payloads = result.get("structures", {}).get(filter_string, {})
        for url, error in _errors_from_client_result(result, filter_string).items():
            if request_origin and not payloads[url].get("data") and (
                "optimization_type" in error.lower() or "response_fields" in error.lower()
            ):
                retry = self._client(base_urls=[url]).get(
                    filter=filter_string, endpoint="structures", response_fields=response_fields
                )
                replacement = retry.get("structures", {}).get(filter_string, {}).get(url)
                if replacement is not None:
                    payloads[url] = replacement
                    self.provider_notes.append(f"{url}: retried without optimization_type")
        self.provider_errors.update(_errors_from_client_result(result, filter_string))
        for url, payload in payloads.items():
            n = len(payload.get("data") or [])
            meta = payload.get("meta") or {}
            more = bool((payload.get("links") or {}).get("next") or meta.get("more_data_available"))
            limit = self.max_results_per_provider
            self.provider_reports[url] = {
                "retrieved": n,
                "limit": limit,
                "possibly_truncated": more or bool(limit > 0 and n >= limit),
                "error": self.provider_errors.get(url),
                "filter": filter_string,
            }
        return _records_from_client_result(result, filter_string)

    def _client(self, *, base_urls: list[str] | None = None):
        OptimadeClient, _ = _load_dependencies()
        kwargs: dict[str, Any] = {
            "max_results_per_provider": self.max_results_per_provider,
            "silent": self.silent,
        }
        if self.http_timeout is not None:
            kwargs["http_timeout"] = self.http_timeout
        if self.max_attempts is not None:
            kwargs["max_attempts"] = self.max_attempts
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

    def _get_cod(self, filter_string: str) -> list[CandidateRecord]:
        """Retry the same OPTIMADE query on HTTP if HTTPS fails.

        Keep the actual transport in each record, but report against the
        registered COD endpoint so callers retain a single database report.
        """
        fields = [*COMMON_STRUCTURE_FIELDS, *COD_FIELDS]
        failures = []
        for url in (COD_BASE_URL, COD_HTTP_URL):
            self.provider_errors.pop(url, None)
            try:
                records = self._get(self._client(base_urls=[url]), filter_string, fields)
                error = self.provider_errors.pop(url, None)
                report = self.provider_reports.pop(url, None)
                if error is None and report is not None:
                    self.provider_errors.pop(COD_BASE_URL, None)
                    self.provider_reports[COD_BASE_URL] = {**report, "endpoint": url}
                    if failures:
                        self.provider_notes.append(
                            f"COD: recovered via {url}; previous errors: {'; '.join(failures)}"
                        )
                    return records
                failures.append(f"{url}: {error or 'missing provider response'}")
            except Exception as exc:
                failures.append(f"{url}: {type(exc).__name__}: {exc!r}")
        error = "; ".join(failures)
        self.provider_errors[COD_BASE_URL] = error
        self.provider_reports[COD_BASE_URL] = {
            "retrieved": 0, "limit": self.max_results_per_provider,
            "possibly_truncated": False, "error": error, "filter": filter_string,
        }
        return []

    def _search_filter(self, filter_string: str, cod_filter_string: str) -> list[CandidateRecord]:
        records: list[CandidateRecord] = []
        self.provider_errors.clear()
        self.provider_notes.clear()
        self.provider_reports.clear()
        if self.database_urls is not None:
            non_cod_urls = [url for url in self.database_urls if not _is_cod_url(url)]
            if non_cod_urls:
                records = self._get(
                    self._client(base_urls=non_cod_urls), filter_string, list(COMMON_STRUCTURE_FIELDS)
                )
        elif self.include_providers is None or any(
            provider != "cod" for provider in self.include_providers
        ):
            records = self._get(self._client(), filter_string, list(COMMON_STRUCTURE_FIELDS))

        include_cod = (
            (self.include_providers is None or "cod" in self.include_providers)
            and "cod" not in (self.exclude_providers or ())
        )
        if self.database_urls is not None:
            include_cod = any(_is_cod_url(url) for url in self.database_urls)
        if not include_cod:
            return records

        # COD is intentionally enriched in a second request. Provider-specific fields are
        # not portable response fields and should not be sent to unrelated databases.
        enriched_cod = self._get_cod(cod_filter_string)

        # Replace the federated COD projection with the richer COD projection.
        non_cod = [record for record in records if record.provider != "cod"]
        return [*enriched_cod, *non_cod]

    def search_formula(self, formula: str) -> tuple[str, list[CandidateRecord]]:
        normalized, filter_string = exact_formula_filter(formula)
        cod_filter = f'chemical_formula_hill = "{normalized}"'
        records = self._search_filter(filter_string, cod_filter)
        if self.elements_fallback:
            records.extend(self._elements_fallback(normalized))
        return normalized, records

    def _elements_fallback(self, normalized_formula: str) -> list[CandidateRecord]:
        """Ask again, by elements, the providers that refused or timed out on the formula filter.

        Only records with the searched reduced formula are kept. A provider that answers is
        removed from ``provider_errors`` and listed in ``provider_notes``.
        """
        retry = [
            url
            for url, error in self.provider_errors.items()
            if _needs_elements_fallback(url, error)
        ]
        if not retry:
            return []
        _, Composition = _load_dependencies()
        fallback = elements_filter(
            sorted(element.symbol for element in Composition(normalized_formula).elements)
        )
        found: list[CandidateRecord] = []
        for url in retry:
            previous = self.provider_errors.pop(url)
            records = self._get(
                self._client(base_urls=[url]), fallback, list(COMMON_STRUCTURE_FIELDS)
            )
            if url in self.provider_errors:  # the elements filter failed too: keep the first error
                self.provider_errors[url] = previous
                continue
            matching = [
                r for r in records if _same_reduced_formula(r.attributes, normalized_formula)
            ]
            found.extend(matching)
            if url in self.provider_reports:
                self.provider_reports[url]["matched_formula"] = len(matching)
                self.provider_reports[url]["fallback"] = True
            self.provider_notes.append(
                f"{_provider_name(url)}: {len(matching)} record(s) found with the elements filter "
                "(the formula filter failed)"
            )
        return found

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
        # Redirect lookups must not overwrite the original search statistics.
        reports, errors = self.provider_reports.copy(), self.provider_errors.copy()
        try:
            records = self._get_cod(filter_string)
            return records[0] if records else None
        finally:
            self.provider_reports = reports
            self.provider_errors = errors
