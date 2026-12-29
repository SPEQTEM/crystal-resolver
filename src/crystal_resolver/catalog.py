"""Database catalogue and provenance-aware inspection, independent of any GUI."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from urllib.parse import urlsplit

from .cluster import FamilyMatcherConfig, _to_pymatgen, candidate_score
from .cod import is_cod, parse_cod_metadata
from .tools.prototype import identify_prototype, prototype_label_text
from .models import CanonicalCandidate, ResolutionResult
from .resolver import CrystalStructureResolver
from .search import COD_BASE_URL, OptimadeSearch

@dataclass(frozen=True)
class Database:
    id: str
    name: str
    provider: str
    url: str


def discover_databases() -> dict:
    """Discover aggregatable child databases, retaining unavailable provider reports."""
    from optimade.utils import get_child_database_links, get_providers

    def children(provider):
        try:
            links = get_child_database_links(dict(provider))
            return [
                Database(
                    id=f"{provider['id']}:{link.id}",
                    name=link.attributes.name or str(link.id),
                    provider=str(provider["id"]),
                    url=str(link.attributes.base_url).rstrip("/"),
                )
                for link in links if link.attributes.base_url
            ], None
        except Exception as exc:
            return [], str(exc)

    # The public registry endpoint (providers.optimade.org/v1/link) is currently
    # unreachable (404): never let a registry failure discard the built-in COD entry.
    try:
        providers = get_providers()
    except Exception as exc:
        providers = []
        errors = {"registry": f"{type(exc).__name__}: {exc}"}
    else:
        errors = {} if providers else {"registry": "No providers returned by registry discovery"}
    databases = {"cod": Database("cod", "Crystallography Open Database", "cod", COD_BASE_URL)}
    with ThreadPoolExecutor(max_workers=8) as executor:
        for provider, (items, error) in zip(providers, executor.map(children, providers)):
            if error:
                errors[str(provider["id"])] = error
            for item in items:
                if item.provider == "cod" or "crystallography.net/cod" in item.url.lower():
                    continue
                if urlsplit(item.url).scheme not in {"https", "http"}:
                    continue
                databases[item.id] = item
    return {
        "databases": [asdict(d) for d in sorted(databases.values(), key=lambda d: d.name.lower())],
        "discovery_errors": errors,
    }


def record_origin(candidate: CanonicalCandidate) -> tuple[str, str]:
    """Classify declared origin; unknown is not a synonym for theoretical."""
    record = candidate.record
    value = record.optimization_type
    if isinstance(value, str):
        value = value.lower()
        if value in ("experimental", "hybrid"):
            return value, "OPTIMADE optimization_type"
        if value in ("local", "global"):
            return "theoretical", "OPTIMADE optimization_type"
        if value in ("none", "indeterminate", "other"):
            return "unknown", "OPTIMADE optimization_type: " + value
    if is_cod(record):
        m = parse_cod_metadata(record.attributes)
        if m.radiation or m.wavelength_angstrom is not None or any(
            x is not None for x in (m.robs, m.rref, m.wrobs, m.wrref)
        ):
            return "experimental", "COD diffraction/refinement metadata (inferred)"
    return "unknown", "No usable declaration"


def _doi(value):
    if not value:
        return None
    text = str(value).strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "http://dx.doi.org/", "doi:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text if text.startswith("10.") and "/" in text else None


def inspect_candidate(candidate: CanonicalCandidate) -> dict:
    record = candidate.record
    origin, basis = record_origin(candidate)
    metadata = asdict(parse_cod_metadata(record.attributes)) if is_cod(record) else None
    status = str((metadata or {}).get("status") or "").lower()
    doi = _doi((metadata or {}).get("doi"))
    return {
        "key": candidate.key,
        "provider": record.provider,
        "provider_url": record.provider_url,
        "structure_id": record.structure_id,
        "formula": record.formula,
        "origin": origin,
        "origin_basis": basis,
        "optimization_type": record.optimization_type,
        "doi": doi,
        "status": status or None,
        "warnings": status == "warnings" or bool((metadata or {}).get("flags"))
            or any("CYCLE" in reason or "CONFLICT" in reason for reason in candidate.canonicalization_reasons),
        "metadata": metadata,
        "nsites": record.attributes.get("nsites"),
        "structure_features": record.attributes.get("structure_features") or [],
        "aliases": [{"key": r.key, "provider_url": r.provider_url,
                     "structure_id": r.structure_id,
                     "doi": _doi(parse_cod_metadata(r.attributes).doi) if is_cod(r) else None}
                    for r in candidate.collapsed_records],
        "canonicalization_reasons": candidate.canonicalization_reasons,
    }


def _geometry(candidate):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    structure = _to_pymatgen(candidate)
    lattice = structure.lattice
    geometry = {
        "abc_angstrom": list(lattice.abc), "angles_deg": list(lattice.angles),
        "volume_angstrom3": lattice.volume, "nsites": len(structure),
        "space_group": None, "space_group_number": None, "crystal_system": None,
        "symprec_angstrom": 0.01, "angle_tolerance_deg": 5.0,
    }
    try:
        sym = SpacegroupAnalyzer(structure, symprec=0.01, angle_tolerance=5)
        geometry.update(space_group=sym.get_space_group_symbol(),
                        space_group_number=sym.get_space_group_number(),
                        crystal_system=sym.get_crystal_system())
    except Exception as exc:
        geometry["symmetry_error"] = str(exc)
    return geometry


def catalog_summary(result: ResolutionResult) -> dict:
    """Compact family and member summaries, without coordinates or CIF payloads.

    Publication counts are DOI counts, never counts of independent experiments.
    The representative's symmetry is derived, not a provider assertion.
    """
    families = []
    for family in result.families:
        members = [inspect_candidate(c) for c in sorted(family.members, key=candidate_score, reverse=True)]
        origins = Counter(m["origin"] for m in members)
        dois = {m["doi"] for m in members if m["doi"]}
        representative = family.representative
        rep_metadata = inspect_candidate(representative).get("metadata") or {}
        prototype = None
        try:
            proto_result = identify_prototype(_to_pymatgen(representative), symprec=0.01)
            if proto_result and proto_result.get("match"):
                prototype = {
                    "text": prototype_label_text(proto_result),
                    "label": proto_result["match"]["label"],
                    "candidates": proto_result["candidates"],
                }
        except Exception:
            prototype = None
        families.append({
            "id": representative.key,
            "formula": representative.record.formula,
            "title": rep_metadata.get("title"),
            "prototype": prototype,
            "representative": representative.key,
            "member_count": len(members),
            "alias_count": sum(len(m["aliases"]) for m in members),
            "publication_count": len(dois),
            "unknown_publication_count": sum(m["doi"] is None for m in members),
            "origin_counts": dict(origins),
            "providers": sorted({m["provider"] for m in members}),
            "geometry": _geometry(representative),
            "members": members,
        })
    return {
        "query": result.query_formula,
        "filter": result.optimade_formula,
        "raw_count": len(result.raw_records),
        "canonical_count": len(result.canonical_candidates),
        "family_count": len(families),
        "provider_sources": sorted({m["provider"] for f in families for m in f["members"]}),
        "families": families,
        "dropped": [{"key": r.key, "reason": reason} for r, reason in result.dropped_records],
        "provider_errors": result.provider_errors,
        "provider_notes": result.provider_notes,
    }


def parse_elements(query):
    import re
    from pymatgen.core import Element

    symbols = list(dict.fromkeys(re.split(r"[\s,;\-]+", query.strip())))
    for symbol in symbols:
        Element(symbol)
    return symbols


def resolve_catalog(query: str, mode: str, databases: list[Database], *,
                    max_results_per_provider: int = 250, search=None) -> tuple[ResolutionResult, dict]:
    """Resolve the selected endpoints with the ordinary CrystalStructureResolver."""
    if not databases:
        raise ValueError("Select at least one database.")
    if not 1 <= max_results_per_provider <= 5000:
        raise ValueError("Result limit must be between 1 and 5000 per database.")
    if not query.strip():
        raise ValueError("Enter a formula or a chemical system.")
    search = search or OptimadeSearch(
        database_urls=tuple(d.url for d in databases),
        max_results_per_provider=max_results_per_provider,
        http_timeout=30, max_attempts=2, request_origin=True,
    )
    matcher = FamilyMatcherConfig()
    resolver = CrystalStructureResolver(search=search, matcher=matcher)
    if mode == "formula":
        result = resolver.resolve_formula(query.strip())
    elif mode == "elements":
        symbols = parse_elements(query)
        result = resolver.resolve_elements(symbols)
    else:
        raise ValueError("Unsupported search mode.")
    summary = catalog_summary(result)
    reports = []
    for d in databases:
        url = COD_BASE_URL if d.provider == "cod" else d.url
        report = next((v for k, v in search.provider_reports.items()
                       if k.rstrip("/") == url.rstrip("/")), None)
        reports.append({"database": asdict(d), **(report or {
            "retrieved": None, "possibly_truncated": True,
            "error": "No response report", "limit": max_results_per_provider,
        })})
    summary["database_reports"] = reports
    summary["matcher"] = asdict(matcher)
    summary["partial"] = bool(result.provider_errors or any(
        p.get("possibly_truncated") or p.get("error") for p in reports
    ))
    return result, summary


def export_candidate(result: ResolutionResult, key: str) -> dict:
    """Export a particular canonical record, not an implicitly changed representative."""
    candidate = next((c for c in result.canonical_candidates if c.key == key), None)
    if candidate is None:
        raise KeyError(key)
    return export_record(candidate, query=result.query_formula, filter_string=result.optimade_formula)


def export_record(candidate: CanonicalCandidate, *, query: str, filter_string: str) -> dict:
    """Export a saved canonical record with its exact OPTIMADE resource."""
    structure = _to_pymatgen(candidate)
    return {
        "cif": structure.to(fmt="cif"),
        "record": inspect_candidate(candidate),
        "geometry": _geometry(candidate),
        "resource": candidate.record.resource,
        "collapsed_resources": [r.resource for r in candidate.collapsed_records],
        "query": query,
        "filter": filter_string,
    }


def filter_catalog(summary: dict, *, formula: str = "", origins=(), providers=(),
                   crystal_system: str = "", no_warnings: bool = False,
                   has_doi: bool = False, min_publications: int = 0,
                   max_robs: float | None = None, include_missing_robs: bool = False,
                   sort: str = "formula") -> list[dict]:
    """Filter members first, then families. Keep global and filtered counts separate.

    R_obs is not interchangeable with R_all, weighted R or other quality metrics.
    Symmetry is that of the original family representative.
    """
    families = []
    for family in summary["families"]:
        if formula and formula.casefold() not in str(family["formula"]).casefold():
            continue
        if crystal_system and family["geometry"]["crystal_system"] != crystal_system:
            continue
        members = []
        for m in family["members"]:
            if origins and m["origin"] not in origins:
                continue
            if providers and m["provider"] not in providers:
                continue
            if no_warnings and m["warnings"]:
                continue
            if has_doi and not m["doi"]:
                continue
            if max_robs is not None:
                value = (m["metadata"] or {}).get("robs")
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    value = None
                if value is None:
                    if not include_missing_robs:
                        continue
                elif not 0 <= value <= max_robs:
                    continue
            members.append(m)
        publications = len({m["doi"] for m in members if m["doi"]})
        if not members or publications < min_publications:
            continue
        families.append({
            **family,
            "members": members,
            "matching_count": len(members),
            "matching_publication_count": publications,
            "matching_origin_counts": dict(Counter(m["origin"] for m in members)),
            "matching_representative": members[0]["key"],
        })
    if sort == "publications":
        families.sort(key=lambda f: (-f["matching_publication_count"], -f["matching_count"], f["id"]))
    elif sort == "records":
        families.sort(key=lambda f: (-f["matching_count"], f["id"]))
    else:
        families.sort(key=lambda f: (str(f["formula"] or ""), -f["matching_count"], f["id"]))
    return families
