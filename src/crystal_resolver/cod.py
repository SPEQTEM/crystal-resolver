from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from .models import CODMetadata, CandidateRecord, CanonicalCandidate

COD_PROVIDER_URL_FRAGMENT = "crystallography.net/cod"

COD_FIELDS: tuple[str, ...] = (
    "_cod_optimal",
    "_cod_duplicateof",
    "_cod_status",
    "_cod_title",
    "_cod_doi",
    "_cod_authors",
    "_cod_journal",
    "_cod_year",
    "_cod_method",
    "_cod_radiation",
    "_cod_wavelength",
    "_cod_celltemp",
    "_cod_cellpressure",
    "_cod_diffrtemp",
    "_cod_diffrpressure",
    "_cod_thermalhist",
    "_cod_pressurehist",
    "_cod_flags",
    "_cod_robs",
    "_cod_rall",
    "_cod_rref",
    "_cod_ri",
    "_cod_wrobs",
    "_cod_wrall",
    "_cod_wrref",
    "_cod_gofobs",
    "_cod_gofall",
    "_cod_gofref",
)


def is_cod(record: CandidateRecord) -> bool:
    return record.provider == "cod" or COD_PROVIDER_URL_FRAGMENT in record.provider_url.lower()


def _as_id(value: Any) -> str | None:
    if value in (None, "", 0, "0"):
        return None
    return str(value)


def parse_cod_metadata(attributes: dict[str, Any]) -> CODMetadata:
    return CODMetadata(
        optimal_id=_as_id(attributes.get("_cod_optimal")),
        duplicate_of=_as_id(attributes.get("_cod_duplicateof")),
        status=attributes.get("_cod_status"),
        title=attributes.get("_cod_title"),
        doi=attributes.get("_cod_doi"),
        authors=attributes.get("_cod_authors"),
        journal=attributes.get("_cod_journal"),
        year=attributes.get("_cod_year"),
        method=attributes.get("_cod_method"),
        radiation=attributes.get("_cod_radiation"),
        wavelength_angstrom=attributes.get("_cod_wavelength"),
        cell_temperature_K=attributes.get("_cod_celltemp"),
        cell_pressure_kPa=attributes.get("_cod_cellpressure"),
        diffraction_temperature_K=attributes.get("_cod_diffrtemp"),
        diffraction_pressure_kPa=attributes.get("_cod_diffrpressure"),
        thermal_history=attributes.get("_cod_thermalhist"),
        pressure_history=attributes.get("_cod_pressurehist"),
        flags=attributes.get("_cod_flags"),
        robs=attributes.get("_cod_robs"),
        rall=attributes.get("_cod_rall"),
        rref=attributes.get("_cod_rref"),
        ri=attributes.get("_cod_ri"),
        wrobs=attributes.get("_cod_wrobs"),
        wrall=attributes.get("_cod_wrall"),
        wrref=attributes.get("_cod_wrref"),
        gofobs=attributes.get("_cod_gofobs"),
        gofall=attributes.get("_cod_gofall"),
        gofref=attributes.get("_cod_gofref"),
    )


def preferred_cod_target(record: CandidateRecord) -> tuple[str | None, str | None]:
    """Return COD's preferred target and the relationship that selected it.

    `_cod_optimal` takes precedence over `_cod_duplicateof`: COD explicitly describes
    the optimal entry as the structure that should be used for inference.
    """

    metadata = parse_cod_metadata(record.attributes)
    if metadata.optimal_id and metadata.optimal_id != record.structure_id:
        return metadata.optimal_id, "COD_OPTIMAL"
    if metadata.duplicate_of and metadata.duplicate_of != record.structure_id:
        return metadata.duplicate_of, "COD_DUPLICATE"
    return None, None


@dataclass(slots=True)
class CanonicalizationResult:
    candidates: list[CanonicalCandidate]
    dropped: list[tuple[CandidateRecord, str]]


def canonicalize_cod_records(
    records: Iterable[CandidateRecord],
    *,
    fetch_cod_by_id: Callable[[str], CandidateRecord | None] | None = None,
    exclude_statuses: frozenset[str] = frozenset({"retracted", "errors"}),
    max_redirect_depth: int = 8,
) -> CanonicalizationResult:
    """Apply COD's own database semantics before any geometric structure matching.

    Non-COD records pass through unchanged. COD records with excluded status are removed.
    Remaining COD records recursively follow `_cod_optimal`, then `_cod_duplicateof`.
    Several source records resolving to the same target are collapsed into one canonical
    candidate, but retained in ``collapsed_records`` for provenance.
    """

    records = list(records)
    non_cod = [record for record in records if not is_cod(record)]
    cod_records = [record for record in records if is_cod(record)]
    cod_by_id = {record.structure_id: record for record in cod_records}
    dropped: list[tuple[CandidateRecord, str]] = []

    def usable(record: CandidateRecord) -> bool:
        status = (parse_cod_metadata(record.attributes).status or "").lower()
        return status not in exclude_statuses

    def get_cod(record_id: str) -> CandidateRecord | None:
        record = cod_by_id.get(record_id)
        if record is not None:
            return record
        if fetch_cod_by_id is None:
            return None
        record = fetch_cod_by_id(record_id)
        if record is not None:
            cod_by_id[record.structure_id] = record
        return record

    def resolve(record: CandidateRecord) -> tuple[CandidateRecord | None, list[str]]:
        current = record
        reasons: list[str] = []
        visited = {current.structure_id}
        for _ in range(max_redirect_depth):
            if not usable(current):
                return None, reasons
            target_id, reason = preferred_cod_target(current)
            if target_id is None:
                return current, reasons
            if target_id in visited:
                return current, [*reasons, "COD_REDIRECT_CYCLE"]
            target = get_cod(target_id)
            if target is None:
                # Never silently pretend that a known preferred target does not exist.
                return None, [*reasons, f"{reason}_TARGET_UNAVAILABLE"]
            visited.add(target_id)
            reasons.append(reason or "COD_REDIRECT")
            current = target
        return None, [*reasons, "COD_REDIRECT_DEPTH_EXCEEDED"]

    grouped: dict[str, CanonicalCandidate] = {}
    for source in cod_records:
        if not usable(source):
            dropped.append((source, f"COD_STATUS_{parse_cod_metadata(source.attributes).status}"))
            continue

        target, reasons = resolve(source)
        if target is None:
            dropped.append((source, reasons[-1] if reasons else "COD_CANONICALIZATION_FAILED"))
            continue
        if not usable(target):
            dropped.append((source, f"COD_TARGET_STATUS_{parse_cod_metadata(target.attributes).status}"))
            continue

        candidate = grouped.get(target.structure_id)
        if candidate is None:
            candidate = CanonicalCandidate(record=target)
            grouped[target.structure_id] = candidate

        if source.structure_id != target.structure_id and all(
            existing.structure_id != source.structure_id for existing in candidate.collapsed_records
        ):
            candidate.collapsed_records.append(source)

        for reason in reasons:
            if reason not in candidate.canonicalization_reasons:
                candidate.canonicalization_reasons.append(reason)

    # Identical provider keys can recur across pagination or fallback searches.
    # Do not count repetitions of the same key as additional determinations.
    passthrough: dict[str, CanonicalCandidate] = {}
    for record in non_cod:
        existing = passthrough.get(record.key)
        if existing is None:
            passthrough[record.key] = CanonicalCandidate(record=record)
            continue
        reason = "REPEATED_RECORD_KEY" if record.resource == existing.record.resource else "CONFLICTING_RECORD_KEY"
        if reason not in existing.canonicalization_reasons:
            existing.canonicalization_reasons.append(reason)
    return CanonicalizationResult(candidates=[*grouped.values(), *passthrough.values()], dropped=dropped)
